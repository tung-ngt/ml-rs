use crate::{
    backend::Backend,
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType},
        Tensor,
    },
};

pub trait Casting: Backend {
    fn cast<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType,
        OutType: FromDataType<InType>;

    fn cast_lossy<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType,
        OutType: LossyFromDataType<InType>;
}
