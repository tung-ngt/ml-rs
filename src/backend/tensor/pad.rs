use crate::{
    backend::Backend,
    tensor::temp::{
        datatype::DataType,
        pad::{PaddingSize, PaddingType},
        Tensor,
    },
};

pub trait Pad
where
    Self: Backend,
{
    fn pad2d<T>(
        batch_inputs: &Tensor<4, T, Self>,
        padding_sizes: (PaddingSize, PaddingSize),
        padding_type: PaddingType<T>,
    ) -> Tensor<4, T, Self>
    where
        T: DataType;
}
