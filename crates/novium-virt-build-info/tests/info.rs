use novium_virt_build_info::{display, short_sha, BuildInfo, BUILD_INFO};

#[test]
fn build_info_fields_are_populated() {
    let info: &BuildInfo = &BUILD_INFO;

    assert!(!info.version.is_empty(), "version must not be empty");
    assert!(!info.git_sha.is_empty(), "git_sha must not be empty");
    assert!(!info.git_branch.is_empty(), "git_branch must not be empty");
    assert!(
        !info.git_describe.is_empty(),
        "git_describe must not be empty"
    );
    assert!(
        !info.build_timestamp.is_empty(),
        "build_timestamp must not be empty"
    );
    assert!(!info.target.is_empty(), "target must not be empty");
}

#[test]
fn short_sha_is_bounded() {
    assert!(
        short_sha().len() <= 12,
        "short_sha should be at most 12 characters"
    );
    assert!(!short_sha().is_empty(), "short_sha must not be empty");
}

#[test]
fn display_contains_version() {
    let rendered = display();
    assert!(
        rendered.contains(BUILD_INFO.version),
        "display output should contain the version: {rendered}"
    );
}
