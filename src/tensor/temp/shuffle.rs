use crate::{
    backend::tensor::shuffle::Shuffle,
    tensor::temp::{datatype::DataType, Tensor},
};

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType,
    B: Shuffle,
{
    pub fn shuffle_batch(&self, shuffled_index: &[usize]) -> Tensor<D, T, B> {
        B::shuffle_batch(self, shuffled_index)
    }
}
