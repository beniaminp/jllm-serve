//! JSON, layered settings, errors: the bottom of the workspace.
//!
//! * [`json`]: port of `json/Json.java` (ordered values, Java-exact writer).
//! * [`javafmt`]: Java's `Double.toString`, `Float.toString`, `Float.parseFloat`, `Character.digit`.
//! * [`properties`]: Java's `.properties` file format.
//! * [`settings`]: port of `config/Settings.java` (raw key/value settings; typed views live in other crates).
//! * [`error`]: the workspace error type.
//!
//! See `rust/docs/01-base-json-settings.md`.

pub mod error;
pub mod javafmt;
pub mod json;
pub mod properties;
pub mod settings;

pub use error::{Error, Result};
pub use json::Value;
pub use settings::Settings;
