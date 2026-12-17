//! Port of `web/tools/ToolRegistry.java`: the built-in tools in Java's order (`BuiltinTools.all`,
//! `describe_image`, `transcribe_audio`, `speak`, `generate_image`, `edit_image`, `generate_video`), their
//! `disabledBuiltins` filter and the `video.enabled` switch, followed by the MCP tools of connected servers (W5).
#![forbid(unsafe_code)]

use super::audio_service::AudioService;
use super::audio_tools::audio_tools;
use super::builtin_tools::builtin_tools;
use super::chat_images::ChatImageStore;
use super::describe_image::DescribeImageTool;
use super::image_service::ImageService;
use super::image_tools::ImageToolSupport;
use super::mcp::McpManager;
use super::model_manager::ModelManager;
use super::settings_service::SettingsService;
use super::tools::{call_with_limits, Tool, ToolInfo, ToolOutcome, ToolRegistry, ToolsConfig};
use super::video_service::VideoService;
use super::video_tool::GenerateVideoTool;
use indexmap::IndexMap;
use jllm_base::Value;
use std::sync::Arc;

/// The default tool registry straight out of Java's `ToolRegistry` constructor (built-ins followed by MCP tools).
pub struct BuiltinToolRegistry {
    config: Arc<ToolsConfig>,
    settings: Arc<SettingsService>,
    builtins: Vec<Arc<dyn Tool>>,
    mcp: Arc<McpManager>,
}

impl BuiltinToolRegistry {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: Arc<ToolsConfig>,
        settings: Arc<SettingsService>,
        models: Arc<ModelManager>,
        chat_images: Arc<ChatImageStore>,
        images: Arc<ImageService>,
        videos: Arc<VideoService>,
        audio: Arc<AudioService>,
        mcp: Arc<McpManager>,
    ) -> BuiltinToolRegistry {
        let mut builtins = builtin_tools(config.clone());
        builtins.push(Arc::new(DescribeImageTool::new(
            models,
            settings.clone(),
            chat_images,
            config.clone(),
        )));
        builtins.extend(audio_tools(audio));
        builtins.extend(ImageToolSupport::all(images));
        builtins.push(Arc::new(GenerateVideoTool::new(videos, settings.clone())));
        BuiltinToolRegistry { config, settings, builtins, mcp }
    }

    fn video_enabled(&self) -> bool {
        self.settings.current().get_bool("video.enabled").unwrap_or(true)
    }
}

impl ToolRegistry for BuiltinToolRegistry {
    fn available(&self) -> Vec<Arc<dyn Tool>> {
        let off = self.config.general().disabled_builtins;
        let video = self.video_enabled();
        let mut out: Vec<Arc<dyn Tool>> = self
            .builtins
            .iter()
            .filter(|t| !off.iter().any(|n| n == t.name()) && (video || t.name() != "generate_video"))
            .cloned()
            .collect();
        out.extend(self.mcp.tools());
        out
    }

    fn describe(&self) -> Vec<ToolInfo> {
        let off = self.config.general().disabled_builtins;
        let video = self.video_enabled();
        let mut out = Vec::new();
        for t in &self.builtins {
            if !video && t.name() == "generate_video" {
                continue;
            }
            out.push(ToolInfo {
                name: t.name().to_string(),
                description: t.description_dynamic(),
                source: t.source().to_string(),
                enabled: !off.iter().any(|n| n == t.name()),
                parameters: t.parameters(),
            });
        }
        for t in self.mcp.tools() {
            out.push(ToolInfo {
                name: t.name().to_string(),
                description: t.description_dynamic(),
                source: t.source().to_string(),
                enabled: true,
                parameters: t.parameters(),
            });
        }
        out
    }

    fn call(&self, tool: &Arc<dyn Tool>, arguments: &IndexMap<String, Value>) -> ToolOutcome {
        let agent = self.config.general().agent;
        call_with_limits(tool.clone(), arguments.clone(), &agent)
    }
}
