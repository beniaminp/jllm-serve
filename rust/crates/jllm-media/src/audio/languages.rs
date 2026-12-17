//! Port of `audio/Languages.java`: the languages Whisper knows, as ISO-639-1 style codes (the `<|en|>` tokens) and their
//! lower-case English names, in the order of the Whisper vocabulary (so the token id is the first id plus the index).

use crate::javastr;

/// Code and English name, in vocabulary order (`Languages.NAMES`, a `LinkedHashMap`).
pub const NAMES: &[(&str, &str)] = &[
    ("en", "english"), ("zh", "chinese"), ("de", "german"), ("es", "spanish"), ("ru", "russian"), ("ko", "korean"),
    ("fr", "french"), ("ja", "japanese"), ("pt", "portuguese"), ("tr", "turkish"), ("pl", "polish"),
    ("ca", "catalan"), ("nl", "dutch"), ("ar", "arabic"), ("sv", "swedish"), ("it", "italian"), ("id", "indonesian"),
    ("hi", "hindi"), ("fi", "finnish"), ("vi", "vietnamese"), ("he", "hebrew"), ("uk", "ukrainian"), ("el", "greek"),
    ("ms", "malay"), ("cs", "czech"), ("ro", "romanian"), ("da", "danish"), ("hu", "hungarian"), ("ta", "tamil"),
    ("no", "norwegian"), ("th", "thai"), ("ur", "urdu"), ("hr", "croatian"), ("bg", "bulgarian"),
    ("lt", "lithuanian"), ("la", "latin"), ("mi", "maori"), ("ml", "malayalam"), ("cy", "welsh"), ("sk", "slovak"),
    ("te", "telugu"), ("fa", "persian"), ("lv", "latvian"), ("bn", "bengali"), ("sr", "serbian"),
    ("az", "azerbaijani"), ("sl", "slovenian"), ("kn", "kannada"), ("et", "estonian"), ("mk", "macedonian"),
    ("br", "breton"), ("eu", "basque"), ("is", "icelandic"), ("hy", "armenian"), ("ne", "nepali"),
    ("mn", "mongolian"), ("bs", "bosnian"), ("kk", "kazakh"), ("sq", "albanian"), ("sw", "swahili"),
    ("gl", "galician"), ("mr", "marathi"), ("pa", "punjabi"), ("si", "sinhala"), ("km", "khmer"), ("sn", "shona"),
    ("yo", "yoruba"), ("so", "somali"), ("af", "afrikaans"), ("oc", "occitan"), ("ka", "georgian"),
    ("be", "belarusian"), ("tg", "tajik"), ("sd", "sindhi"), ("gu", "gujarati"), ("am", "amharic"), ("yi", "yiddish"),
    ("lo", "lao"), ("uz", "uzbek"), ("fo", "faroese"), ("ht", "haitian creole"), ("ps", "pashto"), ("tk", "turkmen"),
    ("nn", "nynorsk"), ("mt", "maltese"), ("sa", "sanskrit"), ("lb", "luxembourgish"), ("my", "myanmar"),
    ("bo", "tibetan"), ("tl", "tagalog"), ("mg", "malagasy"), ("as", "assamese"), ("tt", "tatar"),
    ("haw", "hawaiian"), ("ln", "lingala"), ("ha", "hausa"), ("ba", "bashkir"), ("jw", "javanese"),
    ("su", "sundanese"), ("yue", "cantonese"),
];

/// `Languages.NAMES.get(code)`: the English name of a code.
pub fn name(code: &str) -> Option<&'static str> {
    NAMES.iter().find(|(c, _)| *c == code).map(|(_, n)| *n)
}

/// `Languages.code(s)`: the code for a code ("en", "EN", "<|en|>"), an English name ("English") or a common alias
/// ("burmese", "castilian", ...), or `None`.
pub fn code(s: &str) -> Option<&'static str> {
    let mut k = javastr::trim(s).to_lowercase();
    if k.len() >= 4 && k.starts_with("<|") && k.ends_with("|>") {
        k = k[2..k.len() - 2].to_string();
    }
    if let Some((c, _)) = NAMES.iter().find(|(c, _)| *c == k) {
        return Some(c);
    }
    if let Some((c, _)) = NAMES.iter().find(|(_, n)| *n == k) {
        return Some(c);
    }
    Some(match k.as_str() {
        "burmese" => "my",
        "castilian" => "es",
        "flemish" => "nl",
        "valencian" => "ca",
        "moldavian" | "moldovan" => "ro",
        "letzeburgesch" => "lb",
        "pushto" => "ps",
        "panjabi" => "pa",
        "sinhalese" => "si",
        "haitian" => "ht",
        "mandarin" => "zh",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_names_and_aliases() {
        assert_eq!(code("EN"), Some("en"));
        assert_eq!(code(" <|de|> "), Some("de"));
        assert_eq!(code("German"), Some("de"));
        assert_eq!(code("Burmese"), Some("my"));
        assert_eq!(code("Mandarin"), Some("zh"));
        assert_eq!(code("klingon"), None);
        assert_eq!(name("haw"), Some("hawaiian"));
        assert_eq!(NAMES.len(), 100);
    }
}
