//! Platform adapter exposing shared Rust sessions to browser JavaScript.
mod cantstop;
mod engine;
mod errors;
mod games;
mod hanabi;
mod joint_runtime;
mod learned;
mod loveletter;
mod mcts;
mod pandemic;
mod protocol;
mod runtime;
mod seeds;
mod stochastic;
mod sushigo;
mod thegame;
pub use engine::BrowserEngine;

#[cfg(test)]
mod tests;
