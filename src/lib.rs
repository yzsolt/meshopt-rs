//! meshopt-rs
//!
//! # Features
//!
//! * `experimental`: Enables experimental APIs which have unstable interface and might have implementation that's not fully tested or optimized; experimental flags are always available and marked in their documentation

#![allow(clippy::identity_op)]
#![allow(clippy::erasing_op)]

pub mod cluster;
mod hash;
pub mod index;
pub mod meshlet;
pub mod opacity_map;
pub mod overdraw;
pub mod partition;
pub mod quantize;
#[cfg(feature = "experimental")]
pub mod remesh;
pub mod simplify;
pub mod spatial_order;
pub mod stripify;
pub mod tangent_space;
pub mod util;
pub mod vertex;

use std::ops::{Sub, SubAssign};

pub const INVALID_INDEX: u32 = u32::MAX;

#[derive(Clone, Copy, Default, Debug)]
struct Vector3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vector3 {
    pub fn new(x: f32, y: f32, z: f32) -> Vector3 {
        Self { x, y, z }
    }

    pub fn pos(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    pub fn length_squared(&self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    pub fn length(&self) -> f32 {
        self.length_squared().sqrt()
    }

    pub fn normalize(&mut self) -> f32 {
        let length = self.length();

        if length > 0.0 {
            self.x /= length;
            self.y /= length;
            self.z /= length;
        }

        length
    }
}

impl From<[f32; 3]> for Vector3 {
    fn from(value: [f32; 3]) -> Self {
        Self {
            x: value[0],
            y: value[1],
            z: value[2],
        }
    }
}

impl SubAssign for Vector3 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Sub for Vector3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}
