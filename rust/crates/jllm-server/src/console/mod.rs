//! The web console backend (work packages W1 and W2 of docs/30 §30.9.4): the port of `jllm-web`'s Spring Boot
//! services and controllers that do not need the chat loop or the media pipelines.
//!
//! W1: [`web_properties`], [`log_buffer`], [`api_key`], [`settings_service`], static asset serving via
//! [`static_assets`] (the files of `jllm-web/src/main/resources/static`, copied into `crates/jllm-server/static`).
//! W2: [`model_manager`], [`loaded_model`], [`kv_store`], [`job`], [`hf_link`] and `/api/memory`.
//! W3–W6 endpoints are explicit `Unsupported(... WP Wn)` answers until their packages land.
//!
//! The chapter is `rust/docs/32-console.md`.
#![forbid(unsafe_code)]

pub mod api_key;
pub mod error;
pub mod hf_link;
pub mod job;
pub mod kv_store;
pub mod loaded_model;
pub mod log_buffer;
pub mod model_manager;
pub mod routes;
pub mod settings_service;
pub mod static_assets;
pub mod web_properties;

pub use error::ConsoleError;
pub use job::{JobKind, JobState, JobView};
pub use kv_store::{KvStore, KvStoreView, SavedView};
pub use loaded_model::{Lease, LoadedModel, LoadedModelView};
pub use log_buffer::LogBuffer;
pub use model_manager::{DownloadRequest, LoadRequest, LocalModel, ModelManager, RepoFileView, RepoInfo};
pub use settings_service::{Scope, SettingsService, View as SettingsView};
pub use web_properties::WebProperties;

use crate::handler::{Handler, HandlerError};
use crate::request::Request;
use crate::response::Response;
use crate::HttpServer;
use std::sync::Arc;
use std::time::Instant;

/// The shared console services (the Spring beans of `JllmWebApplication`).
pub struct ConsoleState {
    pub props: WebProperties,
    pub settings: Arc<SettingsService>,
    pub kv_store: Arc<KvStore>,
    pub models: Arc<ModelManager>,
    started: Instant,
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
        let state = Arc::new(ConsoleState {
            props,
            settings,
            kv_store,
            models,
            started: Instant::now(),
        });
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

    pub fn settings(&self) -> &Arc<SettingsService> {
        &self.state.settings
    }

    pub fn kv_store(&self) -> &Arc<KvStore> {
        &self.state.kv_store
    }

    pub fn props(&self) -> &WebProperties {
        &self.state.props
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
    }
}
