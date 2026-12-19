use crate::{
    backend::tensor::subtensor::SubTensor,
    tensor::temp::{datatype::DataType, subtensor::TensorIndex, Tensor},
};

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType,
    B: SubTensor,
{
    pub fn subtensor(&self, indices: &[impl TensorIndex; D]) -> Tensor<D, T, B> {
        let shape = self.shape();
        for i in 0..shape.len() {
            let (start, end) = indices[i].bound();
            let start = start.unwrap_or(0);
            let end = end.unwrap_or(shape[i]);

            assert!(
                end <= shape[i],
                "Index for dim {}: {}..{} out of range for tensor {:?}",
                i,
                start,
                end,
                shape
            );

            assert!(
                start < end,
                "Empty index for dim {}: {}..{} for tensor {:?}",
                i,
                start,
                end,
                shape
            );
        }

        B::subtensor(self, indices)
    }
}
