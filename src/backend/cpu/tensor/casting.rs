use crate::{
    backend::{
        cpu::{storage::CPUStorage, CPU},
        tensor::casting::Casting,
    },
    tensor::temp::{
        datatype::{DataType, FromDataType, LossyFromDataType},
        Tensor,
    },
};

impl Casting for CPU {
    fn cast<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + FromDataType<InType>,
    {
        let data = tensor
            .storage
            .data
            .iter()
            .copied()
            .map(FromDataType::from)
            .collect();

        Tensor {
            storage: CPUStorage { data },
            device: tensor.device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }

    fn cast_lossy<const D: usize, InType, OutType>(
        tensor: &Tensor<D, InType, Self>,
    ) -> Tensor<D, OutType, Self>
    where
        InType: DataType,
        OutType: DataType + LossyFromDataType<InType>,
    {
        let data = tensor
            .storage
            .data
            .iter()
            .copied()
            .map(LossyFromDataType::lossy_from)
            .collect();

        Tensor {
            storage: CPUStorage { data },
            device: tensor.device,
            offset: tensor.offset,
            shape: tensor.shape,
            strides: tensor.strides,
        }
    }
}
