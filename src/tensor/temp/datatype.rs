use std::ops;

use crate::{backend::Backend, tensor::temp::Tensor};

pub trait DataType
where
    Self: Copy,
{
}
impl DataType for f32 {}
impl DataType for i32 {}
impl DataType for i16 {}

pub trait Zero {
    const ZERO: Self;
}

impl Zero for f32 {
    const ZERO: Self = 0.0_f32;
}

impl Zero for i32 {
    const ZERO: Self = 0_i32;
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

impl One for i16 {
    const ONE: Self = 1_i16;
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

impl LossyFromDataType<i32> for f32 {
    fn lossy_from(value: i32) -> Self {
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

impl<const D: usize, T, B> ops::Add for &Tensor<D, T, B>
where
    T: DataType,
    B: Backend,
{
    type Output = Tensor<D, T, B>;
    fn add(self, b_tensor: Self) -> Self::Output {
        Tensor::<D, T, B>::add(self, b_tensor)
    }
}

impl<const D: usize, B> ops::Mul<&Tensor<D, f32, B>> for f32
where
    B: Backend,
{
    type Output = Tensor<D, f32, B>;
    fn mul(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::scale(tensor, self)
    }
}

impl<const D: usize, B> ops::Div<&Tensor<D, f32, B>> for f32
where
    B: Backend,
{
    type Output = Tensor<D, f32, B>;
    fn div(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::value_div(self, tensor)
    }
}

impl<const D: usize, B> ops::Add<&Tensor<D, f32, B>> for f32
where
    B: Backend,
{
    type Output = Tensor<D, f32, B>;
    fn add(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::add_value(tensor, self)
    }
}

impl<const D: usize, B> ops::Sub<&Tensor<D, f32, B>> for f32
where
    B: Backend,
{
    type Output = Tensor<D, f32, B>;
    fn sub(self, tensor: &Tensor<D, f32, B>) -> Self::Output {
        Tensor::value_sub(self, tensor)
    }
}
