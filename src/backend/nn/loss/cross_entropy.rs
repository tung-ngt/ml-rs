use std::ops;

use crate::{
    backend::Backend,
    tensor::{
        datatype::{DataType, Ln, LossyFromDataType},
        Tensor,
    },
};

pub trait CrossEntropyBackend
where
    Self: Backend,
{
    fn cross_entropy_loss<T>(prediction: Tensor<2, T, Self>, target: Tensor<2, T, Self>) -> T
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_grad<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_loss_sum<T>(prediction: Tensor<2, T, Self>, target: Tensor<2, T, Self>) -> T
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_grad_sum<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_loss_no_reduction<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_grad_no_reduction<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_loss_mean_batch<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<1, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_grad_mean_batch<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_loss_mean_feature<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<1, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;

    fn cross_entropy_grad_mean_feature<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>;
}
