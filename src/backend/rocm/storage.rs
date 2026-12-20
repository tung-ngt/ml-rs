use std::sync::Arc;

use crate::{backend::storage::Storage, tensor::datatype::DataType};

#[derive(Clone)]
pub struct ROCmStorage<T>
where
    T: DataType,
{
    pub data: Vec<T>,
}

impl<T> Storage<T> for ROCmStorage<T>
where
    T: DataType,
{
    fn with_data(_data: Arc<[T]>) -> Self {
        unimplemented!()
    }
    fn filled(_size: usize, _value: T) -> Self {
        unimplemented!()
    }

    fn random<G>(_size: usize, _random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        unimplemented!()
    }

    fn index(&self, _flat_index: usize) -> &T {
        unimplemented!()
    }

    fn default(_size: usize) -> Self {
        unimplemented!()
    }

    fn empty() -> Self {
        unimplemented!()
    }

    fn ones(_size: usize) -> Self {
        unimplemented!()
    }

    fn zeros(_size: usize) -> Self {
        unimplemented!()
    }

    fn identity(_size: usize) -> Self {
        unimplemented!()
    }
}
