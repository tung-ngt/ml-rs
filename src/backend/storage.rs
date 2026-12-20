use std::sync::Arc;

use crate::tensor::datatype::DataType;

pub trait Storage<T>
where
    T: DataType,
    Self: Clone,
{
    fn with_data(data: Arc<[T]>) -> Self;
    fn filled(size: usize, value: T) -> Self;
    fn random<G>(size: usize, random_generator: &mut G) -> Self
    where
        G: FnMut() -> T;

    fn index(&self, flat_index: usize) -> &T;

    fn default(size: usize) -> Self;
    fn empty() -> Self;
    fn zeros(size: usize) -> Self;
    fn ones(size: usize) -> Self;
    fn identity(size: usize) -> Self;
}
