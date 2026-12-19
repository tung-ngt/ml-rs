use crate::{
    backend::{rocm::ROCm, tensor::casting::Casting},
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType},
        Tensor,
    },
};

impl Casting for ROCm {
    fn cast<const D: usize, InType, OutType>(
        _tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + FromDataType<InType>,
    {
        unimplemented!()
    }

    fn cast_lossy<const D: usize, InType, OutType>(
        _tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + LossyFromDataType<InType>,
    {
        unimplemented!()
    }
}
