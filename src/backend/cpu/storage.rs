use std::sync::Arc;

use crate::{backend::storage::Storage, tensor::datatype::DataType};

#[derive(Clone)]
pub struct CPUStorage<T>
where
    T: DataType,
{
    pub data: Arc<[T]>,
}

impl<T> Storage<T> for CPUStorage<T>
where
    T: DataType,
{
    fn with_data(data: Arc<[T]>) -> Self {
        Self { data }
    }

    fn filled(size: usize, value: T) -> Self {
        let data = vec![value; size];
        Self { data: data.into() }
    }

    fn random<G>(size: usize, random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        let mut data = Vec::with_capacity(size);

        for _ in 0..size {
            data.push(random_generator());
        }
        Self { data: data.into() }
    }

    fn index(&self, flat_index: usize) -> &T {
        &self.data[flat_index]
    }
    fn default(size: usize) -> Self {
        let data: Vec<T> = vec![T::default(); size];
        Self { data: data.into() }
    }

    fn empty() -> Self {
        let data = vec![T::default()];
        Self { data: data.into() }
    }

    fn zeros(size: usize) -> Self {
        let data: Vec<T> = vec![T::ZERO; size];
        Self { data: data.into() }
    }

    fn ones(size: usize) -> Self {
        let data: Vec<T> = vec![T::ONE; size];
        Self { data: data.into() }
    }

    fn identity(size: usize) -> Self {
        let mut data = vec![T::ZERO; size * size];
        for i in 0..size {
            data[i * size + i] = T::ONE;
        }
        Self { data: data.into() }
    }
}
