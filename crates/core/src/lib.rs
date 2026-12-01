//! Configuration for the deterministic FP32 gradient check.

use serde::Deserialize;

/// Version 1 of the smoke-test configuration.
#[derive(Debug, Deserialize)]
#[serde(try_from = "Fields")]
pub struct SmokeConfig {
    learning_rate: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fields {
    version: u32,
    learning_rate: f32,
}

impl TryFrom<Fields> for SmokeConfig {
    type Error = &'static str;

    fn try_from(fields: Fields) -> Result<Self, Self::Error> {
        if fields.version != 1 {
            return Err("unsupported smoke config version");
        }
        let learning_rate = fields.learning_rate;
        if !(learning_rate > 0.0 && learning_rate < 1.0) {
            return Err("learning_rate must be strictly between zero and one");
        }
        Ok(Self { learning_rate })
    }
}

impl SmokeConfig {
    /// Parse a complete TOML config and reject unknown fields or unsupported versions.
    pub fn parse(source: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(source)
    }

    /// Step size for gradient descent on the sum of squares.
    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_settings() {
        for rate in ["0", "-1", "1", "nan", "inf"] {
            assert!(SmokeConfig::parse(&format!("version=1\nlearning_rate={rate}")).is_err());
        }
        for source in [
            "version=2\nlearning_rate=0.25",
            "version=1",
            "version=1\nlearning_rate=0.25\nextra=true",
        ] {
            assert!(SmokeConfig::parse(source).is_err());
        }
    }
}
