use std::sync::Arc;

use crate::{
    backend::device_tensor::{
        DeviceTensor, DeviceTensorDefault, DeviceTensorIdentity, DeviceTensorOne, DeviceTensorZero,
    },
    tensor::temp::datatype::{DataType, One, Zero},
};

pub struct CPUTensor<T>
where
    T: DataType,
{
    pub data: Arc<[T]>,
}

impl<T> DeviceTensorDefault<T> for CPUTensor<T>
where
    T: DataType + Default,
{
    fn default(size: usize) -> Self {
        let data: Vec<T> = vec![T::default(); size];
        CPUTensor { data: data.into() }
    }

    fn empty() -> Self {
        let data = vec![T::default()];
        CPUTensor { data: data.into() }
    }
}

impl<T> DeviceTensorZero<T> for CPUTensor<T>
where
    T: DataType + Zero,
{
    fn zeros(size: usize) -> Self {
        let data: Vec<T> = vec![T::ZERO; size];
        CPUTensor { data: data.into() }
    }
}

impl<T> DeviceTensorOne<T> for CPUTensor<T>
where
    T: DataType + One,
{
    fn ones(size: usize) -> Self {
        let data: Vec<T> = vec![T::ONE; size];
        CPUTensor { data: data.into() }
    }
}

impl<T> DeviceTensor<T> for CPUTensor<T>
where
    T: DataType,
{
    fn with_data(data: Arc<[T]>) -> Self {
        CPUTensor { data }
    }

    fn filled(size: usize, value: T) -> Self {
        let data = vec![value; size];
        CPUTensor { data: data.into() }
    }

    fn random<G>(size: usize, random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        let mut data = Vec::with_capacity(size);

        for _ in 0..size {
            data.push(random_generator());
        }
        CPUTensor { data: data.into() }
    }

    fn index(&self, flat_index: usize) -> &T {
        &self.data[flat_index]
    }
}

impl<T> DeviceTensorIdentity<T> for CPUTensor<T>
where
    T: DataType + One + Zero,
{
    fn identity(size: usize) -> Self {
        let mut data = vec![T::ZERO; size * size];
        for i in 0..size {
            data[i * size + i] = T::ONE;
        }
        CPUTensor { data: data.into() }
    }
}
