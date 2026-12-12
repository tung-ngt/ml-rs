use std::sync::Arc;

use crate::tensor::temp::datatype::{DataType, One, Zero};

pub trait DeviceTensor<T>
where
    T: DataType,
{
    fn with_data(data: Arc<[T]>) -> Self;
    fn filled(size: usize, value: T) -> Self;
    fn random<G>(size: usize, random_generator: &mut G) -> Self
    where
        G: FnMut() -> T;

    fn index(&self, flat_index: usize) -> &T;
}

pub trait DeviceTensorDefault<T>
where
    T: DataType + Default,
    Self: DeviceTensor<T>,
{
    fn default(size: usize) -> Self;
    fn empty() -> Self;
}

pub trait DeviceTensorZero<T>
where
    T: DataType + Zero,
{
    fn zeros(size: usize) -> Self;
}

pub trait DeviceTensorOne<T>
where
    T: DataType + One,
{
    fn ones(size: usize) -> Self;
}

pub trait DeviceTensorIdentity<T>
where
    T: DataType + One + Zero,
{
    fn identity(size: usize) -> Self;
}
