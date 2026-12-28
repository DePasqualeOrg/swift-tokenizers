// Copyright © Anthony DePasquale

//! UniFFI-exported surface for the Swift backend. This is the sole FFI surface
//! between the Rust core and the Swift adapter in `RustTokenizer.swift`.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value as JsonValue;

use crate::core::error::CoreError;
use crate::core::sidecars::{self, RuntimeConfiguration as CoreRuntimeConfiguration};
use crate::core::template;
use crate::core::tokenizer_core::TokenizerCore;
use crate::core::tokenizer_json;

/// Errors crossing the FFI boundary. The variant set mirrors `core::error::CoreError`
/// minus the FFI-internal "input or output pointer was null" cases that no longer
/// apply once UniFFI manages marshalling. The Swift adapter remaps these onto the
/// existing public `TokenizerError` enum.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum TokenizerError {
    #[error("Tokenizer configuration is missing.")]
    MissingConfig,
    #[error("Chat template error: {message}")]
    ChatTemplate { message: String },
    #[error("Tokenizer configuration mismatch: {message}")]
    MismatchedConfig { message: String },
    #[error("{message}")]
    Internal { message: String },
}

impl From<CoreError> for TokenizerError {
    fn from(error: CoreError) -> Self {
        match error {
            CoreError::MissingConfig => Self::MissingConfig,
            CoreError::ChatTemplate(message) => Self::ChatTemplate { message },
            CoreError::MismatchedConfig(message) => Self::MismatchedConfig { message },
            CoreError::Internal(message) => Self::Internal { message },
        }
    }
}

/// Pair of input texts for a single batch entry. Mirrors the
/// `tokenizers::Input::Single` / `Input::Pair` shape.
#[derive(Debug, uniffi::Record)]
pub struct EncodeInput {
    pub text: String,
    pub text_pair: Option<String>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct NamedChatTemplate {
    pub name: String,
    pub template: String,
}

/// How chat-template content is sourced. Mirrors the public Swift
/// `TokenizerRuntimeConfiguration.ChatTemplateSource` shape verbatim.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum ChatTemplateSource {
    None,
    Literal { template: String },
    Named { templates: Vec<NamedChatTemplate> },
}

/// Special tokens, max length, and chat-template settings sourced from the
/// tokenizer's `tokenizer_config.json` and chat-template sidecars.
#[derive(Debug, Clone, uniffi::Record)]
pub struct RuntimeConfiguration {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unknown_token: Option<String>,
    pub sep_token: Option<String>,
    pub pad_token: Option<String>,
    pub cls_token: Option<String>,
    pub mask_token: Option<String>,
    pub additional_special_tokens: Vec<String>,
    pub clean_up_tokenization_spaces: bool,
    pub model_max_length: Option<u64>,
    pub chat_template: ChatTemplateSource,
}

impl TryFrom<CoreRuntimeConfiguration> for RuntimeConfiguration {
    type Error = TokenizerError;

    fn try_from(value: CoreRuntimeConfiguration) -> Result<Self, Self::Error> {
        let chat_template = chat_template_source_from_json(value.chat_template)?;
        Ok(Self {
            bos_token: value.bos_token,
            eos_token: value.eos_token,
            unknown_token: value.unknown_token,
            sep_token: value.sep_token,
            pad_token: value.pad_token,
            cls_token: value.cls_token,
            mask_token: value.mask_token,
            additional_special_tokens: value.additional_special_tokens,
            clean_up_tokenization_spaces: value.clean_up_tokenization_spaces,
            model_max_length: value.model_max_length,
            chat_template,
        })
    }
}

impl From<RuntimeConfiguration> for CoreRuntimeConfiguration {
    fn from(value: RuntimeConfiguration) -> Self {
        Self {
            bos_token: value.bos_token,
            eos_token: value.eos_token,
            unknown_token: value.unknown_token,
            sep_token: value.sep_token,
            pad_token: value.pad_token,
            cls_token: value.cls_token,
            mask_token: value.mask_token,
            additional_special_tokens: value.additional_special_tokens,
            clean_up_tokenization_spaces: value.clean_up_tokenization_spaces,
            model_max_length: value.model_max_length,
            chat_template: chat_template_source_to_json(value.chat_template),
        }
    }
}

fn chat_template_source_from_json(
    value: Option<JsonValue>,
) -> Result<ChatTemplateSource, TokenizerError> {
    match value {
        None | Some(JsonValue::Null) => Ok(ChatTemplateSource::None),
        Some(JsonValue::String(template)) => Ok(ChatTemplateSource::Literal { template }),
        Some(JsonValue::Array(entries)) => {
            let mut templates = Vec::with_capacity(entries.len());
            for entry in entries {
                let name = entry
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| TokenizerError::MismatchedConfig {
                        message: "Named chat template entry is missing a string `name` field"
                            .to_owned(),
                    })?
                    .to_owned();
                let template = entry
                    .get("template")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| TokenizerError::MismatchedConfig {
                        message: "Named chat template entry is missing a string `template` field"
                            .to_owned(),
                    })?
                    .to_owned();
                templates.push(NamedChatTemplate { name, template });
            }
            Ok(ChatTemplateSource::Named { templates })
        }
        Some(other) => Err(TokenizerError::MismatchedConfig {
            message: format!(
                "Unsupported chat_template JSON shape: expected null, string, or array, got {}",
                shape_name(&other)
            ),
        }),
    }
}

fn chat_template_source_to_json(source: ChatTemplateSource) -> Option<JsonValue> {
    match source {
        ChatTemplateSource::None => None,
        ChatTemplateSource::Literal { template } => Some(JsonValue::String(template)),
        ChatTemplateSource::Named { templates } => Some(JsonValue::Array(
            templates
                .into_iter()
                .map(|template| {
                    let mut object = serde_json::Map::with_capacity(2);
                    object.insert("name".to_owned(), JsonValue::String(template.name));
                    object.insert("template".to_owned(), JsonValue::String(template.template));
                    JsonValue::Object(object)
                })
                .collect(),
        )),
    }
}

fn shape_name(value: &JsonValue) -> &'static str {
    match value {
        JsonValue::Null => "null",
        JsonValue::Bool(_) => "boolean",
        JsonValue::Number(_) => "number",
        JsonValue::String(_) => "string",
        JsonValue::Array(_) => "array",
        JsonValue::Object(_) => "object",
    }
}

/// Read-once metadata returned alongside the tokenizer handle from each
/// constructor. Mirrors `st_tokenizer_descriptor_t` minus the lifetime
/// boilerplate that UniFFI handles.
#[derive(Debug, uniffi::Record)]
pub struct TokenizerDescriptor {
    pub runtime_configuration: RuntimeConfiguration,
    pub bos_token_id: Option<i32>,
    pub eos_token_id: Option<i32>,
    pub unknown_token_id: Option<i32>,
    pub base_vocab_size: u64,
    pub total_vocab_size: u64,
}

#[derive(uniffi::Object)]
pub struct Tokenizer {
    core: TokenizerCore,
}

#[uniffi::export]
impl Tokenizer {
    /// Builds a tokenizer from a directory containing `tokenizer.json` plus
    /// the standard sidecar files (`tokenizer_config.json`, optional
    /// `chat_template.{jinja,json}`).
    #[uniffi::constructor]
    pub fn from_directory(directory_path: String) -> Result<Arc<Self>, TokenizerError> {
        let core = TokenizerCore::from_directory(Path::new(&directory_path))?;
        Ok(Arc::new(Self { core }))
    }

    /// Builds a tokenizer from a directory using a runtime configuration
    /// supplied by the caller. The directory must still contain `tokenizer.json`,
    /// but sidecar lookups are skipped — every special token, max length, and
    /// chat template comes from `runtime_configuration`.
    #[uniffi::constructor]
    pub fn from_directory_with_runtime_configuration(
        directory_path: String,
        runtime_configuration: RuntimeConfiguration,
    ) -> Result<Arc<Self>, TokenizerError> {
        let artifacts = tokenizer_json::load_artifacts(Path::new(&directory_path))?;
        let core = TokenizerCore::from_artifacts_and_runtime_configuration(
            artifacts,
            runtime_configuration.into(),
        )?;
        Ok(Arc::new(Self { core }))
    }

    /// Returns the read-once metadata captured at construction time.
    pub fn descriptor(&self) -> Result<TokenizerDescriptor, TokenizerError> {
        let metadata = self.core.metadata.clone();
        Ok(TokenizerDescriptor {
            runtime_configuration: metadata.runtime_configuration.try_into()?,
            bos_token_id: metadata.bos_token_id,
            eos_token_id: metadata.eos_token_id,
            unknown_token_id: metadata.unknown_token_id,
            base_vocab_size: metadata.base_vocab_size as u64,
            total_vocab_size: metadata.total_vocab_size as u64,
        })
    }

    pub fn tokenize(&self, text: String) -> Result<Vec<String>, TokenizerError> {
        Ok(self.core.tokenize(&text)?)
    }

    pub fn encode(
        &self,
        text: String,
        text_pair: Option<String>,
        add_special_tokens: bool,
    ) -> Result<Vec<i32>, TokenizerError> {
        Ok(self
            .core
            .encode(&text, text_pair.as_deref(), add_special_tokens)?)
    }

    pub fn encode_batch(
        &self,
        inputs: Vec<EncodeInput>,
        add_special_tokens: bool,
    ) -> Result<Vec<Vec<i32>>, TokenizerError> {
        let parsed_inputs = inputs
            .into_iter()
            .map(|input| (input.text, input.text_pair))
            .collect();
        Ok(self.core.encode_batch(parsed_inputs, add_special_tokens)?)
    }

    pub fn decode(
        &self,
        token_ids: Vec<i32>,
        skip_special_tokens: bool,
    ) -> Result<String, TokenizerError> {
        Ok(self.core.decode(&token_ids, skip_special_tokens)?)
    }

    pub fn convert_token_to_id(&self, token: String) -> Option<i32> {
        self.core.convert_token_to_id(&token)
    }

    pub fn convert_id_to_token(&self, token_id: i32) -> Option<String> {
        self.core.convert_id_to_token(token_id)
    }

    /// Renders a chat template to token IDs. `context_json` is the JSON
    /// representation of the template variables (`messages`, `tools`, etc.);
    /// the Swift adapter stringifies its `[String: Any]` context once before
    /// calling here.
    pub fn apply_chat_template(
        &self,
        template: String,
        context_json: String,
        truncation: bool,
        max_length: Option<u64>,
    ) -> Result<Vec<i32>, TokenizerError> {
        let context: JsonValue =
            serde_json::from_str(&context_json).map_err(|err| TokenizerError::Internal {
                message: format!("invalid context JSON: {err}"),
            })?;
        let max_length = max_length
            .map(|value| {
                usize::try_from(value).map_err(|_| TokenizerError::Internal {
                    message: "max_length does not fit in usize".to_owned(),
                })
            })
            .transpose()?;
        Ok(self
            .core
            .apply_chat_template(&template, context, truncation, max_length)?)
    }
}

/// Reads the tokenizer's runtime configuration from a directory without
/// constructing a tokenizer. Mirrors `st_load_tokenizer_runtime_configuration`.
#[uniffi::export]
pub fn load_runtime_configuration(
    directory_path: String,
) -> Result<RuntimeConfiguration, TokenizerError> {
    let configuration = sidecars::load_runtime_configuration_only(Path::new(&directory_path));
    configuration.try_into()
}

/// Renders a Jinja chat template to a string. `context_json` is the JSON
/// representation of the template variables. Mirrors `st_render_template`.
#[uniffi::export]
pub fn render_template(template: String, context_json: String) -> Result<String, TokenizerError> {
    let context: JsonValue =
        serde_json::from_str(&context_json).map_err(|err| TokenizerError::Internal {
            message: format!("invalid context JSON: {err}"),
        })?;
    let environment = template::make_environment();
    Ok(template::render(&environment, &template, &context)?)
}
