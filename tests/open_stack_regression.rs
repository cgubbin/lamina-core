//! The accepted open-stack outputs remain bit for bit equal to published 0.2.0.
//!
//! Compare both versions in the same process, compiler and platform. A hash
//! recorded on a different libc/compiler cannot establish same-environment
//! preservation of floating-point bits. The historical hash fixture remains a
//! record of its original environment; it is not a portable numerical reference.
mod current {
    use lamina_core as core_api;
    include!("support/open_stack_capture.rs");
}
mod published {
    use lamina_core_reference as core_api;
    include!("support/open_stack_capture.rs");
}

#[test]
fn open_stack_results_are_unchanged_bit_for_bit() {
    let actual = current::lines();
    let reference = published::lines();
    assert_eq!(actual.len(), reference.len(), "quantity count differs");
    for (index, (actual, reference)) in actual.iter().zip(&reference).enumerate() {
        assert_eq!(
            actual, reference,
            "same-environment reference line {index} differs"
        );
    }
}
