use std::ops;

use crate::{
    backend::{cpu::CPU, nn::loss::cross_entropy::CrossEntropyBackend},
    tensor::{
        datatype::{DataType, Ln, LossyFromDataType},
        Tensor,
    },
};

impl CrossEntropyBackend for CPU {
    fn cross_entropy_loss<T>(prediction: Tensor<2, T, Self>, target: Tensor<2, T, Self>) -> T
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        prediction
            .apply(|x| {
                let min_value = T::lossy_from(1e-7);
                let x = if x < min_value { min_value } else { x };
                -x.ln()
            })
            .mul_elem(&target)
            .sum()
            / T::lossy_from(prediction.no_elements() as f32)
    }

    fn cross_entropy_grad<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        target
            .div_elem(&prediction.apply(|x| {
                let min_value = T::lossy_from(1e-7);
                if x < min_value {
                    min_value
                } else {
                    x
                }
            }))
            .scale(-T::ONE / T::lossy_from(prediction.no_elements() as f32))
    }

    fn cross_entropy_loss_sum<T>(prediction: Tensor<2, T, Self>, target: Tensor<2, T, Self>) -> T
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        prediction
            .apply(|x| {
                let min_value = T::lossy_from(1e-7);
                let x = if x < min_value { min_value } else { x };
                -x.ln()
            })
            .mul_elem(&target)
            .sum()
    }

    fn cross_entropy_grad_sum<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        target
            .div_elem(&prediction.apply(|x| {
                let min_value = T::lossy_from(1e-7);
                if x < min_value {
                    min_value
                } else {
                    x
                }
            }))
            .scale(-T::ONE)
    }

    fn cross_entropy_loss_no_reduction<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        prediction
            .apply(|x| {
                let min_value = T::lossy_from(1e-7);
                let x = if x < min_value { min_value } else { x };
                -x.ln()
            })
            .mul_elem(&target)
    }

    fn cross_entropy_grad_no_reduction<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        target
            .div_elem(&prediction.apply(|x| {
                let min_value = T::lossy_from(1e-7);
                if x < min_value {
                    min_value
                } else {
                    x
                }
            }))
            .scale(-T::ONE)
    }

    fn cross_entropy_loss_mean_batch<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<1, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        prediction
            .apply(|x| {
                let min_value = T::lossy_from(1e-7);
                let x = if x < min_value { min_value } else { x };
                -x.ln()
            })
            .mul_elem(&target)
            .sum_row()
            .scale(T::ONE / T::lossy_from(prediction.shape()[0] as f32))
    }

    fn cross_entropy_grad_mean_batch<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        target
            .div_elem(&prediction.apply(|x| {
                let min_value = T::lossy_from(1e-7);
                if x < min_value {
                    min_value
                } else {
                    x
                }
            }))
            .scale(-T::ONE / T::lossy_from(prediction.shape()[0] as f32))
    }

    fn cross_entropy_loss_mean_feature<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<1, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        prediction
            .apply(|x| {
                let min_value = T::lossy_from(1e-7);
                let x = if x < min_value { min_value } else { x };
                -x.ln()
            })
            .mul_elem(&target)
            .sum_col()
            .scale(T::ONE / T::lossy_from(prediction.shape()[1] as f32))
    }

    fn cross_entropy_grad_mean_feature<T>(
        prediction: Tensor<2, T, Self>,
        target: Tensor<2, T, Self>,
    ) -> Tensor<2, T, Self>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        target
            .div_elem(&prediction.apply(|x| {
                let min_value = T::lossy_from(1e-7);
                if x < min_value {
                    min_value
                } else {
                    x
                }
            }))
            .scale(-T::ONE / T::lossy_from(prediction.shape()[1] as f32))
    }
}
