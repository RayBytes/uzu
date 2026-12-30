use uzu_engine_macros::uzu_test;

use super::{Access, RangeSet};

#[uzu_test]
fn linear_hazards_match_range_sets() {
    // Exercise partial aliases, adjacent spans and read-after-read at
    // GPU-sized offsets. Compare against the original interval union.
    let base = 1u64 << 36;
    for mask in 0..8 {
        let recent: Vec<_> = [(0, 4), (4, 12), (16, 24)]
            .into_iter()
            .enumerate()
            .map(|(i, (start, end))| Access {
                range: (base + start..base + end).into(),
                write: mask & (1 << i) != 0,
            })
            .collect();
        let mut reads = RangeSet::<u64>::new();
        let mut writes = RangeSet::<u64>::new();
        for a in &recent {
            if a.write {
                writes.insert(a.range.into());
            } else {
                reads.insert(a.range.into());
            }
        }
        for start in 0..26 {
            for end in start + 1..=27 {
                for write in [false, true] {
                    let range = base + start..base + end;
                    let expected = writes.overlaps(&range) || (write && reads.overlaps(&range));
                    let a = Access {
                        range: range.into(),
                        write,
                    };
                    assert_eq!(recent.iter().any(|&b| a.conflicts(b)), expected);
                }
            }
        }
    }
}
