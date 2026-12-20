//! Keeps a reply within what the request asked for: a JSON answer, or a required tool call.

use super::protocol::{
    declared_tool_names, muse_structured_sampler, MuseToolChoice, EOM_ID, EOT_ID, MESSAGE_ID, START_ID, STOP_IDS,
};
use crate::model_engine::TokenGuide;
use crate::structured::{Schema, StructuredSampler, TokenVocabulary};
use serde_json::Value;

enum Place {
    /// Between messages.
    Idle,
    /// After `<|start|>`, with the text so far.
    Header(Vec<u8>),
    /// In a message that does not settle the request.
    Other,
    /// In the JSON answer.
    Json,
    /// In a tool call.
    Call,
}

/// Leaves reasoning and everything else unrestricted as far as possible: only message
/// headers, the end of the turn and the JSON answer are constrained.
pub struct MuseGuide<'a> {
    vocabulary: &'a TokenVocabulary,
    json: Option<StructuredSampler<'a>>,
    /// Message headers that may open. Empty once the request is settled.
    headers: Vec<String>,
    place: Place,
}

impl<'a> MuseGuide<'a> {
    /// `None` if the request leaves the reply free. The prompt ends with `<|start|>assistant`.
    pub fn new(
        schema: Option<&'a Schema>,
        tools: &[Value],
        choice: &MuseToolChoice,
        vocabulary: &'a TokenVocabulary,
    ) -> Option<Self> {
        let mut recipients = vec!["self".to_owned()];
        if schema.is_some() {
            recipients.push("user".into());
        } else {
            if !matches!(choice, MuseToolChoice::Required | MuseToolChoice::Named(_)) {
                return None;
            }
            recipients.push("commentary".into());
            let names = declared_tool_names(tools).into_iter();
            recipients.extend(names.filter(|name| choice.allows_name(name)));
        }
        Some(Self {
            vocabulary,
            json: schema.map(|s| muse_structured_sampler(s, vocabulary, None)),
            headers: recipients.iter().map(|r| format!("assistant to={r}")).collect(),
            place: Place::Header(b"assistant".to_vec()),
        })
    }

    /// The JSON grammar applies to the next token.
    pub fn json_mask_active(&self) -> bool {
        matches!(self.place, Place::Json)
    }

    /// The JSON answer is complete.
    pub fn json_complete(&self) -> bool {
        self.json_mask_active() && self.json.as_ref().is_some_and(StructuredSampler::closed)
    }
}

impl TokenGuide for MuseGuide<'_> {
    fn restricts(&self) -> bool {
        !self.headers.is_empty()
    }

    fn allows(&self, token: u32) -> bool {
        if self.headers.is_empty() {
            return true;
        }
        match &self.place {
            Place::Idle => token == START_ID,
            Place::Header(text) if token == MESSAGE_ID => self.headers.iter().any(|h| h.as_bytes() == text),
            Place::Header(text) => self.vocabulary.piece(token).is_some_and(|piece| {
                let rest = |h: &String| h.as_bytes().strip_prefix(text.as_slice()).is_some_and(|r| r.starts_with(piece));
                self.headers.iter().any(rest)
            }),
            // A message in progress can only hand over to the next one.
            Place::Other => !STOP_IDS.contains(&token) && token != START_ID,
            Place::Json => self.json.as_ref().is_some_and(|json| json.allows(token)),
            Place::Call => true,
        }
    }

    fn mask(&mut self, logits: &mut [f32]) -> Result<(), String> {
        if let (Place::Json, Some(json)) = (&self.place, &mut self.json) {
            return json.mask(logits);
        }
        for (token, logit) in logits.iter_mut().enumerate() {
            if !self.allows(token as u32) {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn accept(&mut self, token: u32) -> Result<bool, String> {
        match (&mut self.place, token) {
            (Place::Json, _) => {
                let Some(json) = &mut self.json else { return Ok(true) };
                json.accept(token)?;
                return Ok(!json.closed());
            }
            (Place::Call, EOM_ID | EOT_ID) => {
                self.headers.clear();
                self.place = Place::Idle;
            }
            (_, EOM_ID) => self.place = Place::Idle,
            (_, START_ID) => self.place = Place::Header(Vec::new()),
            (Place::Header(text), MESSAGE_ID) => {
                self.place = match text.strip_prefix(b"assistant to=") {
                    Some(b"user") if self.json.is_some() => Place::Json,
                    Some(b"self" | b"commentary" | b"user") | None => Place::Other,
                    Some(_) => Place::Call,
                };
            }
            (Place::Header(text), _) => text.extend(self.vocabulary.piece(token).unwrap_or_default()),
            _ => {}
        }
        Ok(true)
    }
}
