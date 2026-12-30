//! Local continuation proposals for long copies with sparse edits. All inputs
//! come from this request's committed history; every proposal still goes through
//! the ordinary target verifier and sampler.
use super::latest_match;

const ANCHOR: usize = 32;
const TAIL: usize = 4;
const SHIFT: usize = 8;
const MAX_GAP: usize = 48;
const ENTRIES: usize = 6;

// Append-only within one stream. A link is the exclusive end of a triple;
// zero is the empty sentinel. Every hit, including the whole 32-token
// anchor, is compared in full. At 1M tokens this uses 4 MiB + 1 MiB.
#[derive(Default)]
struct SuffixIndex {
    heads: Vec<u32>,
    previous: Vec<u32>,
}

impl SuffixIndex {
    const MIN_HISTORY: usize = 4096;

    fn bucket(
        &self,
        tail: &[u64],
    ) -> usize {
        let key = tail[0].rotate_left(36) ^ tail[1].rotate_left(18) ^ tail[2];
        (key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - self.heads.len().ilog2())) as usize
    }

    fn find(
        &mut self,
        past: &[u64],
        suffix: &[u64],
    ) -> Option<usize> {
        let n = past.len();
        if n < Self::MIN_HISTORY || n > u32::MAX as usize || suffix.len() < 3 {
            return latest_match(past, suffix);
        }
        if self.heads.is_empty() || (n > self.heads.len() * 16 && self.heads.len() < 1 << 18) {
            self.heads = vec![0; (n.next_power_of_two() / 4).min(1 << 18)];
            self.previous = Vec::with_capacity(n.next_power_of_two());
        }
        // A second source search can ask for a shorter prefix than the first.
        if n > self.previous.len() + 2 {
            self.previous.reserve(n - 2 - self.previous.len());
            for triple in past[self.previous.len()..].windows(3) {
                let key = self.bucket(triple);
                let end = self.previous.len() + 3;
                self.previous.push(std::mem::replace(&mut self.heads[key], end as u32));
            }
        }
        let key = self.bucket(&suffix[suffix.len() - 3..]);
        let mut end = self.heads[key] as usize;
        for _ in 0..64 {
            let start = end.checked_sub(suffix.len())?;
            if end <= n && &past[start..end] == suffix {
                return Some(start);
            }
            end = self.previous[end - 3] as usize;
        }
        // A very common triple or a hash collision must not hide a match.
        latest_match(&past[..n.min(end)], suffix)
    }
}

struct Rule {
    before: Vec<u64>,
    after: Vec<u64>,
    confirmed: bool,
}

#[derive(Clone, Copy)]
struct Cursor {
    source: usize,
    committed: usize,
    limit: usize,
}

#[derive(Default)]
pub(super) struct Continuation {
    cursor: Option<Cursor>,
    rules: Vec<Rule>,
    index: SuffixIndex,
}

impl Continuation {
    pub(super) fn consensus(
        &mut self,
        history: &[u64],
        vocab: usize,
    ) -> Option<Vec<u32>> {
        let mut find = |past: &[u64], suffix: &[u64]| self.index.find(past, suffix);
        super::shared_chain(history, vocab, 5, 7, &mut find)
            .or_else(|| super::shared_chain(history, vocab, 3, 4, &mut find))
    }

    fn learn(
        &mut self,
        before: &[u64],
        after: &[u64],
    ) {
        if before == after {
            return;
        }
        let common = before.iter().zip(after).take_while(|(a, b)| a == b).count();
        let (before, after) = (&before[common..], &after[common..]);
        let tail = before.iter().rev().zip(after.iter().rev()).take_while(|(a, b)| a == b).count();
        let (before, after) = (&before[..before.len() - tail], &after[..after.len() - tail]);
        if !(1..=SHIFT).contains(&before.len()) || !(1..=SHIFT).contains(&after.len()) {
            return;
        }
        if let Some(rule) = self.rules.iter_mut().find(|r| r.before == before) {
            rule.confirmed = rule.after == after;
            if !rule.confirmed {
                rule.after.clear();
                rule.after.extend_from_slice(after);
            }
            return;
        }
        if self.rules.len() == ENTRIES {
            self.rules.remove(0);
        }
        self.rules.push(Rule {
            before: before.to_vec(),
            after: after.to_vec(),
            confirmed: false,
        });
    }

    fn advance(
        &mut self,
        history: &[u64],
        last: Cursor,
    ) -> Option<usize> {
        let fresh = history.get(last.committed..)?;
        if fresh.is_empty() || fresh.len() > MAX_GAP {
            return None;
        }
        let source = &history[last.source..last.limit];
        if source.starts_with(fresh) {
            return Some(last.source + fresh.len());
        }
        // A short suffix is trustworthy only near an existing long anchor, at
        // one unambiguous offset. A failed proposal cannot teach any rule.
        if fresh.len() < TAIL + 1 {
            return None;
        }
        let tail = &fresh[fresh.len() - TAIL..];
        let expected = last.source + fresh.len();
        let mut candidates = (expected.saturating_sub(SHIFT).max(last.source + 1)..=(expected + SHIFT).min(last.limit))
            .filter(|&i| &history[i - TAIL..i] == tail);
        let next = candidates.next()?;
        if candidates.next().is_some() {
            return None;
        }
        self.learn(&history[last.source..next], fresh);
        Some(next)
    }

    pub(super) fn propose(
        &mut self,
        history: &[u64],
        width: usize,
        vocab: usize,
    ) -> Option<Vec<u32>> {
        if width < 2 {
            return None;
        }
        let committed = history.len();
        let (past, suffix) = history.split_at(committed.checked_sub(ANCHOR)?);
        let resumed = self.cursor.and_then(|last| self.advance(history, last).map(|i| (i, last.limit)));
        let (source, limit) = if let Some(cursor) = resumed {
            cursor
        } else {
            if self.cursor.is_some_and(|last| committed.saturating_sub(last.committed) > MAX_GAP) {
                self.cursor = None;
                self.rules.clear();
            }
            let end = past.len().checked_sub(width - 1)?;
            let source = self.index.find(&past[..end], suffix)? + ANCHOR;
            self.rules.clear();
            (source, past.len())
        };
        // Do not advance the cursor on a truncated source or invalid token.
        self.cursor = None;
        let valid = |&t: &u64| (t < vocab as u64).then_some(t as u32);
        let mut tokens = Vec::with_capacity(width);
        tokens.push(valid(history.last()?)?);
        let mut rest = &history[source..limit];
        while tokens.len() < width {
            if let Some(rule) =
                self.rules.iter().filter(|r| r.confirmed && rest.starts_with(&r.before)).max_by_key(|r| r.before.len())
            {
                for id in rule.after.iter().take(width - tokens.len()) {
                    tokens.push(valid(id)?);
                }
                rest = &rest[rule.before.len()..];
            } else {
                let (id, tail) = rest.split_first()?;
                tokens.push(valid(id)?);
                rest = tail;
            }
        }
        self.cursor = Some(Cursor {
            source,
            committed,
            limit,
        });
        Some(tokens)
    }
}

#[cfg(test)]
mod tests {
    use uzu_engine_macros::uzu_test;

    use super::{SuffixIndex, latest_match};

    fn sequence(n: usize) -> Vec<u64> {
        // Repeated triples mixed with unique runs stress collision handling.
        (0..n as u64)
            .map(|i| {
                if i % 32 < 9 {
                    i % 4
                } else {
                    (i * 127 % 65537) + 7
                }
            })
            .collect()
    }

    #[uzu_test]
    fn lookup_index_agrees_on_growing_and_shorter_prefixes() {
        let history = sequence(65536);
        let mut index = SuffixIndex::default();
        for end in (4080..65535).step_by(751) {
            for n in [3, 5, 32] {
                for stop in [end, end - 37, end / 2] {
                    let past = &history[..stop];
                    for offset in [7, end - n, stop - n] {
                        let suffix = &history[offset..offset + n];
                        assert_eq!(index.find(past, suffix), latest_match(past, suffix));
                    }
                }
            }
        }
    }

    #[uzu_test]
    fn lookup_index_common_suffix_preserves_exact_match() {
        let mut index = SuffixIndex::default();
        let mut history = vec![1; 10000];
        history[4321] = 2;
        let suffix = &[2, 1, 1, 1, 1];
        assert_eq!(index.find(&history, suffix), Some(4321));
        assert_eq!(index.find(&history[..4326], suffix), Some(4321));
        assert_eq!(index.find(&history[..4325], suffix), None);
    }

    #[uzu_test]
    #[ignore]
    fn measure_lookup_cpu() {
        use std::{hint::black_box, time::Instant};
        for len in [8192usize, 131072, 1048576] {
            let history = sequence(len + 1024);
            let mut index = SuffixIndex::default();
            let start = Instant::now();
            black_box(index.find(&history[..len], &[0, 0, 0]));
            let build = start.elapsed();
            let mut sums = [0, 0];
            let mut ns = [0, 0];
            for pass in 0..2 {
                let start = Instant::now();
                for i in 0..1024 {
                    let n = len + i;
                    for width in [3, 5, 32] {
                        let suffix = black_box(&history[n - width..n]);
                        let earlier = &history[..n - width - 32];
                        let found = if pass == 0 {
                            latest_match(earlier, suffix)
                        } else {
                            index.find(earlier, suffix)
                        };
                        sums[pass] += black_box(found).unwrap_or(0);
                    }
                }
                ns[pass] = start.elapsed().as_nanos() / 1024;
            }
            assert_eq!(sums[0], sums[1]);
            eprintln!("LOOKUP_NS len={len} build_us={} scalar={} index={}", build.as_micros(), ns[0], ns[1]);
        }
    }
}
