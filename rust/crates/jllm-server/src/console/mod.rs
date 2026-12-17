//! The web console backend (work packages W1–W7 of docs/30 §30.9.4): the port of `jllm-web`'s Spring Boot
//! services and controllers, static front end and MCP client.
//!
//! W1: [`web_properties`], [`log_buffer`], [`api_key`], [`settings_service`], static asset serving via
//! [`static_assets`] (the files of `jllm-web/src/main/resources/static`, copied into `crates/jllm-server/static`).
//! W2: [`model_manager`], [`loaded_model`], [`kv_store`], [`job`], [`hf_link`] and `/api/memory`.
//! W3: [`chat`] (`/api/chat` streaming with the tool loop), [`openai_controller`], [`chat_support`], [`reasoning`],
//! [`tool_call_format`], [`web_images`] and the [`tools`] seam.
//! W4: [`builtin_tools`], [`builtin_registry`], [`integrations`] and the media tool factories of [`media_tools`].
//! W5: [`mcp`], [`mcp_transport`], [`mcp_stdio`], [`mcp_http`] and [`mcp_sse`] (the MCP client transports).
//! W6: [`image_controller`], [`video_controller`], [`audio_controller`], their services/stores and media model jobs.
//! Chapters: W1/W2 `rust/docs/32-console.md`; W3 `39-console-chat.md`; W4 `41-console-tools.md`;
//! W5 `44-console-mcp.md`; W6 `42-console-media.md`.
#![forbid(unsafe_code)]

pub mod api_key;
pub mod audio_controller;
pub mod audio_service;
pub mod audio_store;
pub mod builtin_registry;
pub mod builtin_tools;
pub mod chat;
pub mod chat_support;
pub mod error;
pub mod hf_link;
pub mod image_controller;
pub mod image_service;
pub mod image_store;
pub mod images_controller;
pub mod integrations;
pub mod job;
pub mod kv_store;
pub mod launch;
pub mod loaded_model;
pub mod log_buffer;
pub mod mcp;
pub mod mcp_http;
pub mod mcp_sse;
pub mod mcp_stdio;
pub mod mcp_transport;
pub mod media_http;
pub mod media_tools;
pub mod model_manager;
pub mod openai_controller;
pub mod reasoning;
pub mod routes;
pub mod settings_service;
pub mod static_assets;
pub mod tool_call_format;
pub mod tools;
pub mod video_controller;
pub mod video_service;
pub mod web_images;
pub mod web_properties;

pub use builtin_registry::BuiltinToolRegistry;
pub use error::ConsoleError;
pub use integrations::IntegrationReply;
pub use job::{JobKind, JobState, JobView};
pub use kv_store::{KvStore, KvStoreView, SavedView};
pub use loaded_model::{Lease, LoadedModel, LoadedModelView};
pub use log_buffer::LogBuffer;
pub use mcp::McpManager;
pub use model_manager::{DownloadRequest, LoadRequest, LocalModel, ModelManager, RepoFileView, RepoInfo};
pub use reasoning::ReasoningSplitter;
pub use settings_service::{Scope, SettingsService, View as SettingsView};
pub use tool_call_format::{Call as ToolCall, Holdback, Parsed as ParsedToolCalls, ToolCallFormat};
pub use tools::{
    Agent, EmptyTools, Fetch, General, GeneralInput, Search, Tool, ToolInfo, ToolOutcome, ToolRegistry,
    ToolsConfig,
};
pub use web_properties::WebProperties;

use crate::handler::{Handler, HandlerError};
use crate::request::Request;
use crate::response::Response;
use crate::HttpServer;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

/// The shared console services (the Spring beans of `JllmWebApplication`).
pub struct ConsoleState {
    pub props: WebProperties,
    pub settings: Arc<SettingsService>,
    pub kv_store: Arc<KvStore>,
    pub models: Arc<ModelManager>,
    pub tools_config: Arc<ToolsConfig>,
    pub chat_images: Arc<Mutex<image_store::ImageStore>>,
    pub mcp: Arc<McpManager>,
    tools: RwLock<Arc<dyn ToolRegistry>>,
    pub(crate) openai_counter: AtomicU64,
    pub(crate) thinking_noted: AtomicBool,
    started: Instant,
}

impl ConsoleState {
    /// The tool registry W4/W5 attach; `EmptyTools` until then.
    pub fn tool_registry(&self) -> Arc<dyn ToolRegistry> {
        self.tools.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn set_tool_registry(&self, registry: Arc<dyn ToolRegistry>) {
        *self.tools.write().unwrap_or_else(|e| e.into_inner()) = registry;
    }
}

struct ConsoleHandler(Arc<ConsoleState>);

impl Handler for ConsoleHandler {
    fn handle(&self, req: &Request, res: &mut Response) -> Result<(), HandlerError> {
        routes::handle(&self.0, req, res)
    }
}

/// The console HTTP server on the SV1 [`HttpServer`]: static files, `/api/*`, `/v1/models`, with the API-key filter.
pub struct ConsoleServer {
    state: Arc<ConsoleState>,
    http: HttpServer,
}

impl ConsoleServer {
    /// Builds the settings service, KV store and model manager from `props`, binds the server and starts the
    /// configured `jllm.web.autoload` loads.
    pub fn new(
        props: WebProperties,
        host: &str,
        port: u16,
        http_options: crate::Options,
    ) -> Result<ConsoleServer, ConsoleError> {
        let settings = Arc::new(SettingsService::new(&props)?);
        let kv_store = Arc::new(KvStore::new(&props));
        let models = ModelManager::new(settings.clone(), props.clone(), kv_store.clone());
        ConsoleServer::with_managers(props, settings, kv_store, models, host, port, http_options)
    }

    /// A server with injected services (tests: a model registered with `register_for_test`).
    pub fn with_managers(
        props: WebProperties,
        settings: Arc<SettingsService>,
        kv_store: Arc<KvStore>,
        models: Arc<ModelManager>,
        host: &str,
        port: u16,
        http_options: crate::Options,
    ) -> Result<ConsoleServer, ConsoleError> {
        LogBuffer::global().set_capacity(props.log_lines);
        let tools_config = Arc::new(ToolsConfig::load(&props)?);
        let chat_images = Arc::new(Mutex::new(image_store::ImageStore::new()));
        let mcp = Arc::new(McpManager::new(tools_config.clone()));
        let registry = Arc::new(BuiltinToolRegistry::new(
            tools_config.clone(),
            settings.clone(),
            models.clone(),
            chat_images.clone(),
            models.images().clone(),
            models.videos().clone(),
            models.audio().clone(),
            mcp.clone(),
        ));
        let state = Arc::new(ConsoleState {
            props,
            settings,
            kv_store,
            models,
            tools_config,
            chat_images,
            mcp,
            tools: RwLock::new(registry),
            openai_counter: AtomicU64::new(0),
            thinking_noted: AtomicBool::new(false),
            started: Instant::now(),
        });
        state.mcp.start();
        if let Err(e) = state.models.autoload() {
            log_buffer::err(format!("autoload: {e}"));
        }
        let http = HttpServer::bind(host, port, http_options, ConsoleHandler(state.clone()))
            .map_err(|e| ConsoleError::internal(e.to_string()))?;
        Ok(ConsoleServer { state, http })
    }

    pub fn state(&self) -> &Arc<ConsoleState> {
        &self.state
    }

    pub fn models(&self) -> &Arc<ModelManager> {
        &self.state.models
    }

    pub fn images(&self) -> &Arc<image_service::ImageService> {
        self.state.models.images()
    }

    pub fn videos(&self) -> &Arc<video_service::VideoService> {
        self.state.models.videos()
    }

    pub fn audio(&self) -> &Arc<audio_service::AudioService> {
        self.state.models.audio()
    }

    pub fn image_service(&self) -> &Arc<image_service::ImageService> {
        self.state.models.images()
    }

    pub fn video_service(&self) -> &Arc<video_service::VideoService> {
        self.state.models.videos()
    }

    pub fn audio_service(&self) -> &Arc<audio_service::AudioService> {
        self.state.models.audio()
    }

    pub fn chat_images(&self) -> &Arc<Mutex<image_store::ImageStore>> {
        &self.state.chat_images
    }

    pub fn settings(&self) -> &Arc<SettingsService> {
        &self.state.settings
    }

    pub fn kv_store(&self) -> &Arc<KvStore> {
        &self.state.kv_store
    }

    pub fn props(&self) -> &WebProperties {
        &self.state.props
    }

    /// Attaches the tool registry (W4/W5 plug the built-in tools and MCP here; tests use a fake one).
    pub fn set_tool_registry(&self, registry: Arc<dyn ToolRegistry>) {
        self.state.set_tool_registry(registry);
    }

    pub fn tool_registry(&self) -> Arc<dyn ToolRegistry> {
        self.state.tool_registry()
    }

    pub fn tools_config(&self) -> &Arc<ToolsConfig> {
        &self.state.tools_config
    }

    pub fn mcp(&self) -> &Arc<McpManager> {
        &self.state.mcp
    }
    pub fn port(&self) -> u16 {
        self.http.port()
    }

    pub fn serve(&self) {
        self.http.serve();
    }

    pub fn close(&self) {
        self.http.close();
    }
}

impl Drop for ConsoleServer {
    fn drop(&mut self) {
        self.close();
        self.state.mcp.shutdown();
    }
}
