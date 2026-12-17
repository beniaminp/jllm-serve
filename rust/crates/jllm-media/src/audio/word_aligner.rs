//! Port of `audio/WordAligner.java`: word timestamps from Whisper's cross-attention, the method of OpenAI's
//! `whisper.timing`. A few decoder heads (the checkpoint's `alignment_heads`) attend to the audio a token is about to be
//! written for; their attention over the window's frames is renormalised over the audio that is there, standardised
//! across tokens, median filtered along time (width 7) and averaged over the heads. Dynamic time warping finds the
//! monotonic path through that token-by-time matrix, and the time at which the path enters a token's row is that
//! token's start. Words are runs of tokens; punctuation is merged into its neighbour; over-long words at pauses and
//! segment edges are trimmed (`tidy`).
//!
//! The loops keep Java's shape so that each line can be compared with the original.

#![allow(clippy::needless_range_loop)]

use jllm_tokenizer::tokenizer::Tokenizer;

use crate::javastr;

/// `WordAligner.Timing`: a word with its tokens and its times in seconds from the window start (the caller adds the
/// window's offset).
#[derive(Clone, Debug, PartialEq)]
pub struct Timing {
    pub word: String,
    pub tokens: Vec<i32>,
    pub start: f64,
    pub end: f64,
}

const MEDIAN_WIDTH: usize = 7;
/// One encoder position = 20 ms.
const TOKENS_PER_SECOND: f64 = 50.0;
/// Languages whose words are single characters (`CJK` in Java): no space marks a word there.
const CJK: [&str; 6] = ["zh", "ja", "th", "lo", "my", "yue"];
const PREPEND: &str = "\"'“¿([{-";
const APPEND: &str = "\"'.。,，!！?？:：”)]}、";
const MARKS: &str = ".。!！?？";
/// `"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"`, Python's `string.punctuation`.
const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

/// Word timings of one window.
///
/// `weights` holds, per alignment head, the cross-attention probabilities `[rows][positions]` of all `rows` tokens of
/// `[sot sequence, <|notimestamps|>, text..., eot]`; `used` is the number of encoder positions that hold audio (the
/// window's frames / 2); `skip` is the length of the sot sequence, the index of the predictor row of the first text
/// token; `text` are the text tokens and `language` decides how words are split.
#[allow(clippy::too_many_arguments)]
pub fn align(
    weights: &[Vec<f32>],
    rows: usize,
    positions: usize,
    used: usize,
    skip: usize,
    text: &[i32],
    language: Option<&str>,
    tok: &Tokenizer,
    eot: i32,
) -> Vec<Timing> {
    let n = text.len();
    if n == 0 || used < 2 {
        return Vec::new();
    }
    let h = weights.len();
    let cols = used;
    // renormalise over the used positions, standardise over the token axis per column, median filter
    let mut filtered: Vec<Vec<f32>> = vec![vec![0f32; rows * cols]; h];
    for k in 0..h {
        let w = &weights[k];
        let m = &mut filtered[k];
        for r in 0..rows {
            let mut sum = 0f64;
            for c in 0..cols {
                sum += f64::from(w[r * positions + c]);
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for c in 0..cols {
                m[r * cols + c] = (f64::from(w[r * positions + c]) * inv) as f32;
            }
        }
        for c in 0..cols {
            let mut mean = 0f64;
            for r in 0..rows {
                mean += f64::from(m[r * cols + c]);
            }
            mean /= rows as f64;
            let mut var = 0f64;
            for r in 0..rows {
                let d = f64::from(m[r * cols + c]) - mean;
                var += d * d;
            }
            let std = (var / rows as f64).sqrt();
            for r in 0..rows {
                m[r * cols + c] = if std > 0.0 {
                    ((f64::from(m[r * cols + c]) - mean) / std) as f32
                } else {
                    0.0
                };
            }
        }
        median_filter(m, rows, cols);
    }
    // matrix rows skip ..= skip + n (the predictors of the n text tokens and of the eot), mean over the heads
    let nr = n + 1;
    let mut cost = vec![vec![0f64; cols]; nr];
    for r in 0..nr {
        for c in 0..cols {
            let mut s = 0f64;
            for k in 0..h {
                s += f64::from(filtered[k][(skip + r) * cols + c]);
            }
            cost[r][c] = -s / h as f64;
        }
    }
    let (text_idx, time_idx) = dtw(&cost);
    // time of each row's first appearance on the path
    let mut jump = vec![-1f64; nr];
    let mut last: isize = -1;
    for i in 0..text_idx.len() {
        if text_idx[i] as isize != last {
            jump[text_idx[i]] = time_idx[i] as f64 / TOKENS_PER_SECOND;
            last = text_idx[i] as isize;
        }
    }
    // words
    let mut with_eot = text.to_vec();
    with_eot.push(eot);
    let (words, word_tokens) = split_words(&with_eot, language, tok, eot);
    if words.len() <= 1 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut boundary = 0usize;
    for w in 0..words.len() - 1 {
        let next = boundary + word_tokens[w].len();
        out.push(Timing {
            word: words[w].clone(),
            tokens: word_tokens[w].clone(),
            start: jump[boundary],
            end: jump[next],
        });
        boundary = next;
    }
    out
}

/// `WordAligner.tidy`: OpenAI's duration clean-up (a word longer than twice the median at a sentence mark or after one
/// is shortened) and the merging of punctuation into its neighbour.
pub fn tidy(alignment: &mut [Timing]) {
    let mut durations: Vec<f64> = alignment.iter().map(|t| t.end - t.start).filter(|&d| d != 0.0).collect();
    durations.sort_by(|a, b| a.total_cmp(b));
    let mut median = 0f64;
    if !durations.is_empty() {
        let len = durations.len();
        median = if len % 2 == 1 {
            durations[len / 2]
        } else {
            (durations[len / 2 - 1] + durations[len / 2]) / 2.0
        };
    }
    median = median.min(0.7);
    let max = median * 2.0;
    if !durations.is_empty() {
        for i in 1..alignment.len() {
            let (word, start, end) = (alignment[i].word.clone(), alignment[i].start, alignment[i].end);
            if end - start > max {
                if MARKS.contains(word.as_str()) && !word.is_empty() {
                    alignment[i].end = start + max;
                } else {
                    let prev = alignment[i - 1].word.clone();
                    if !prev.is_empty() && MARKS.contains(prev.as_str()) {
                        alignment[i].start = end - max;
                    }
                }
            }
        }
    }
    merge_punctuations(alignment);
}

/// `WordAligner.mergePunctuations`: an opening mark joins the word after it, a closing mark joins the word before it.
fn merge_punctuations(a: &mut [Timing]) {
    let len = a.len() as isize;
    let mut i: isize = len - 2;
    let mut j: isize = len - 1;
    while i >= 0 {
        let (iu, ju) = (i as usize, j as usize);
        let prev_stripped = javastr::strip(&a[iu].word).to_string();
        if a[iu].word.starts_with(' ') && PREPEND.contains(prev_stripped.as_str()) && !prev_stripped.is_empty() {
            let joined = format!("{}{}", a[iu].word, a[ju].word);
            let mut toks = a[iu].tokens.clone();
            toks.extend_from_slice(&a[ju].tokens);
            a[ju].word = joined;
            a[ju].tokens = toks;
            a[iu].word.clear();
            a[iu].tokens.clear();
        } else {
            j = i;
        }
        i -= 1;
    }
    let mut i: usize = 0;
    let mut j: usize = 1;
    while j < a.len() {
        if !a[i].word.ends_with(' ') && !a[j].word.is_empty() && APPEND.contains(a[j].word.as_str()) {
            let joined = format!("{}{}", a[i].word, a[j].word);
            let mut toks = a[i].tokens.clone();
            toks.extend_from_slice(&a[j].tokens);
            a[i].word = joined;
            a[i].tokens = toks;
            a[j].word.clear();
            a[j].tokens.clear();
        } else {
            i = j;
        }
        j += 1;
    }
}

/// `WordAligner.splitWords`: tokens grouped into words. CJK languages are split per character; elsewhere a new word
/// starts at a token with a leading space, at punctuation, or at a special token. The list is `(words, tokens)`.
fn split_words(tokens: &[i32], language: Option<&str>, tok: &Tokenizer, eot: i32) -> (Vec<String>, Vec<Vec<i32>>) {
    let (subwords, sub_tokens) = split_on_unicode(tokens, tok);
    if language.is_some_and(|l| CJK.contains(&l)) {
        return (subwords, sub_tokens);
    }
    let mut words: Vec<String> = Vec::new();
    let mut word_tokens: Vec<Vec<i32>> = Vec::new();
    for (sub, st) in subwords.iter().zip(sub_tokens.iter()) {
        let special = st[0] >= eot;
        let with_space = sub.starts_with(' ');
        // `"...".contains(stripped)`: a substring test, so the empty string counts as punctuation too
        let punctuation = PUNCTUATION.contains(javastr::strip(sub));
        if special || with_space || punctuation || words.is_empty() {
            words.push(sub.clone());
            word_tokens.push(st.clone());
        } else {
            let last = words.len() - 1;
            words[last].push_str(sub);
            word_tokens[last].extend_from_slice(st);
        }
    }
    (words, word_tokens)
}

/// `WordAligner.splitOnUnicode`: groups of tokens that each decode to complete characters. A multi-byte character that
/// the tokens split is kept in one group: a group ends where its decode has no U+FFFD, or where the whole text has one
/// at the same UTF-16 position. Indices are UTF-16 units, as in Java.
fn split_on_unicode(tokens: &[i32], tok: &Tokenizer) -> (Vec<String>, Vec<Vec<i32>>) {
    let full: Vec<u16> = tok.decode(tokens).encode_utf16().collect();
    let mut words = Vec::new();
    let mut groups = Vec::new();
    let mut cur: Vec<i32> = Vec::new();
    let mut offset = 0usize;
    for &t in tokens {
        cur.push(t);
        let decoded = tok.decode(&cur);
        let units: Vec<u16> = decoded.encode_utf16().collect();
        let bad = units.iter().position(|&c| c == 0xFFFD);
        let end_group = match bad {
            None => true,
            Some(b) => offset + b < full.len() && full[offset + b] == 0xFFFD,
        };
        if end_group {
            offset += units.len();
            words.push(decoded);
            groups.push(cur.clone());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        words.push(tok.decode(&cur));
        groups.push(cur);
    }
    (words, groups)
}

/// Median over a window of 7 along each row, with reflect padding (`WordAligner.medianFilter`).
fn median_filter(m: &mut [f32], rows: usize, cols: usize) {
    let pad = MEDIAN_WIDTH / 2;
    let mut padded = vec![0f32; cols + 2 * pad];
    for r in 0..rows {
        let o = r * cols;
        for i in 0..pad {
            padded[i] = m[o + (cols - 1).min(pad - i)]; // reflect: x[pad], ..., x[1]
            padded[pad + cols + i] = m[o + (cols as isize - 2 - i as isize).max(0) as usize]; // x[n-2], x[n-3], ...
        }
        padded[pad..pad + cols].copy_from_slice(&m[o..o + cols]);
        for c in 0..cols {
            let mut win = [0f32; MEDIAN_WIDTH];
            win.copy_from_slice(&padded[c..c + MEDIAN_WIDTH]);
            win.sort_by(|a, b| a.total_cmp(b));
            m[o + c] = win[pad];
        }
    }
}

/// Dynamic time warping over a cost matrix `[n][m]` (steps: diagonal, down, right; ties prefer the diagonal, then
/// down). Returns the path's row and column indices in order, as OpenAI's `dtw_cpu`.
pub(crate) fn dtw(x: &[Vec<f64>]) -> (Vec<usize>, Vec<usize>) {
    let n = x.len();
    let m = x[0].len();
    let mut cost = vec![vec![f64::INFINITY; m + 1]; n + 1];
    cost[0][0] = 0.0;
    let mut trace = vec![vec![0u8; m + 1]; n + 1];
    for j in 1..=m {
        for i in 1..=n {
            let c0 = cost[i - 1][j - 1];
            let c1 = cost[i - 1][j];
            let c2 = cost[i][j - 1];
            let (c, t) = if c0 < c1 && c0 < c2 {
                (c0, 0u8)
            } else if c1 < c0 && c1 < c2 {
                (c1, 1)
            } else {
                (c2, 2)
            };
            cost[i][j] = x[i - 1][j - 1] + c;
            trace[i][j] = t;
        }
    }
    for j in 0..=m {
        trace[0][j] = 2;
    }
    for i in 0..=n {
        trace[i][0] = 1;
    }
    let (mut i, mut j) = (n, m);
    let mut path: Vec<(usize, usize)> = Vec::new();
    while i > 0 || j > 0 {
        path.push((i - 1, j - 1));
        match trace[i][j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    path.reverse();
    (path.iter().map(|p| p.0).collect(), path.iter().map(|p| p.1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The AudioTest `aligner` check: dtw on a 3 x 6 matrix with a cheap diagonal-ish band is monotonic from corner to
    /// corner and enters the third row at the third cheap pair of columns (column 4).
    #[test]
    fn dtw_path_is_monotonic_and_enters_rows_at_the_cheap_columns() {
        let mut cost = vec![vec![1f64; 6]; 3];
        cost[0][0] = 0.0;
        cost[0][1] = 0.0;
        cost[1][2] = 0.0;
        cost[1][3] = 0.0;
        cost[2][4] = 0.0;
        cost[2][5] = 0.0;
        let (rows, cols) = dtw(&cost);
        for i in 1..rows.len() {
            assert!(rows[i] >= rows[i - 1] && cols[i] >= cols[i - 1], "monotonic at step {i}");
        }
        assert_eq!((rows[0], cols[0]), (0, 0));
        assert_eq!((rows[rows.len() - 1], cols[cols.len() - 1]), (2, 5));
        let first_of_row2 = rows.iter().position(|&r| r == 2).map(|i| cols[i]);
        assert_eq!(first_of_row2, Some(4));
    }

    #[test]
    fn median_filter_reflects_at_the_edges() {
        // one row: 1 9 2 8 3 7 4 6; the window of 7 centred on each column, reflect padded
        let mut m: Vec<f32> = vec![1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0];
        median_filter(&mut m, 1, 8);
        // column 0: window x3 x2 x1 x0 x1 x2 x3 = 8 8 9 1 9 2 8 -> sorted 1 2 8 8 8 9 9 -> 8
        assert_eq!(m[0], 8.0);
        // column 3: window of x0..x6 = 1 9 2 8 3 7 4 -> sorted 1 2 3 4 7 8 9 -> 4
        assert_eq!(m[3], 4.0);
    }

    #[test]
    fn mergepunctuation_joins_closing_marks_to_the_word_before() {
        let mut a = vec![
            Timing { word: " Hello".into(), tokens: vec![1], start: 0.0, end: 0.5 },
            Timing { word: ".".into(), tokens: vec![2], start: 0.5, end: 0.6 },
        ];
        merge_punctuations(&mut a);
        assert_eq!(a[0].word, " Hello.");
        assert_eq!(a[0].tokens, vec![1, 2]);
        assert_eq!(a[1].word, "");
        assert!(a[1].tokens.is_empty());
    }
}
