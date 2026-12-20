use core::f32;
use std::ops;

use crate::{backend::tensor::math_ops::MathOps, tensor::Tensor};

pub trait DataType
where
    Self: Copy
        + ops::Add<Output = Self>
        + ops::Mul<Output = Self>
        + ops::Sub<Output = Self>
        + ops::Div<Output = Self>
        + ops::AddAssign
        + ops::MulAssign
        + ops::SubAssign
        + ops::DivAssign
        + PartialEq
        + PartialOrd
        + Zero
        + One
        + Extreme
        + Default,
{
}

impl DataType for f32 {}
impl DataType for i32 {}
impl DataType for usize {}
impl DataType for i16 {}

pub trait Extreme {
    const MAX: Self;
    const MIN: Self;
}

impl Extreme for f32 {
    const MAX: Self = f32::MAX;
    const MIN: Self = f32::MIN;
}

impl Extreme for i32 {
    const MAX: Self = i32::MAX;
    const MIN: Self = i32::MIN;
}

impl Extreme for usize {
    const MAX: Self = usize::MAX;
    const MIN: Self = usize::MIN;
}

impl Extreme for i16 {
    const MAX: Self = i16::MAX;
    const MIN: Self = i16::MIN;
}

pub trait Zero {
    const ZERO: Self;
}

impl Zero for f32 {
    const ZERO: Self = 0.0_f32;
}

impl Zero for i32 {
    const ZERO: Self = 0_i32;
}

impl Zero for usize {
    const ZERO: Self = 0_usize;
}

impl Zero for i16 {
    const ZERO: Self = 0_i16;
}

pub trait One {
    const ONE: Self;
}

impl One for f32 {
    const ONE: Self = 1.0_f32;
}

impl One for i32 {
    const ONE: Self = 1_i32;
}

impl One for usize {
    const ONE: Self = 1_usize;
}

impl One for i16 {
    const ONE: Self = 1_i16;
}

pub trait Exp {
    fn exp(self) -> Self;
}

impl Exp for f32 {
    fn exp(self) -> Self {
        f32::exp(self)
    }
}

pub trait Ln {
    fn ln(self) -> Self;
}

impl Ln for f32 {
    fn ln(self) -> Self {
        f32::ln(self)
    }
}

pub trait FromDataType<InType>
where
    InType: DataType,
    Self: DataType,
{
    fn from(value: InType) -> Self;
}

pub trait LossyFromDataType<InType>
where
    InType: DataType,
    Self: DataType,
{
    fn lossy_from(value: InType) -> Self;
}

impl LossyFromDataType<f32> for usize {
    fn lossy_from(value: f32) -> Self {
        value as usize
    }
}

impl LossyFromDataType<f32> for f32 {
    fn lossy_from(value: f32) -> Self {
        value
    }
}

impl LossyFromDataType<i32> for f32 {
    fn lossy_from(value: i32) -> Self {
        value as f32
    }
}

impl LossyFromDataType<usize> for f32 {
    fn lossy_from(value: usize) -> Self {
        value as f32
    }
}

impl<InType, OutType> FromDataType<InType> for OutType
where
    InType: DataType,
    OutType: DataType + From<InType>,
{
    fn from(value: InType) -> Self {
        value.into()
    }
}

impl<const D: usize, B> ops::Mul<&Tensor<D, f32, B>> for f32
where
    B: MathOps,
{
    type Output = Tensor<D, f32, B>;
    fn mul(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::scale(tensor, self)
    }
}

impl<const D: usize, B> ops::Div<&Tensor<D, f32, B>> for f32
where
    B: MathOps,
{
    type Output = Tensor<D, f32, B>;
    fn div(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::value_div(self, tensor)
    }
}

impl<const D: usize, B> ops::Add<&Tensor<D, f32, B>> for f32
where
    B: MathOps,
{
    type Output = Tensor<D, f32, B>;
    fn add(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::add_value(tensor, self)
    }
}

impl<const D: usize, B> ops::Sub<&Tensor<D, f32, B>> for f32
where
    B: MathOps,
{
    type Output = Tensor<D, f32, B>;
    fn sub(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::value_sub(self, tensor)
    }
}
