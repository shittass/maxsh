//! The `maxgrep` physical-limit search engine as an embeddable, Windows-mmap-accelerated,
//! daemon-reentrant library crate powering `maxsh`.

pub mod budget;
pub mod cli;
pub mod decompress;
pub mod engine;
pub mod scan;
pub mod simd;
pub mod walk;

#[cfg(test)]
mod tests;
