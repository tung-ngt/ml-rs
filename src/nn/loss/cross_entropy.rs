use std::{marker, ops};

use crate::{
    backend::nn::loss::cross_entropy::CrossEntropyBackend,
    nn::Loss,
    tensor::{
        datatype::{DataType, Ln, LossyFromDataType},
        Tensor,
    },
};

use super::reduction;

#[derive(Default)]
pub struct CrossEntropy<R, B>
where
    R: reduction::Reduction,
    B: CrossEntropyBackend,
{
    _marker: marker::PhantomData<R>,
    _marker1: marker::PhantomData<B>,
}

impl<B> CrossEntropy<reduction::Mean, B>
where
    B: CrossEntropyBackend,
{
    pub fn loss<T>(&mut self, prediction: Tensor<2, T, B>, target: Tensor<2, T, B>) -> T
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_loss(prediction, target)
    }
}

impl<T, B> Loss<2, T, B> for CrossEntropy<reduction::Mean, B>
where
    T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    B: CrossEntropyBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<2, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_grad(prediction, target)
    }
}

impl<B> CrossEntropy<reduction::Sum, B>
where
    B: CrossEntropyBackend,
{
    pub fn loss<T>(&mut self, prediction: Tensor<2, T, B>, target: Tensor<2, T, B>) -> T
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_loss_sum(prediction, target)
    }
}

impl<T, B> Loss<2, T, B> for CrossEntropy<reduction::Sum, B>
where
    T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    B: CrossEntropyBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<2, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_grad_sum(prediction, target)
    }
}

impl<B> CrossEntropy<reduction::NoReduction, B>
where
    B: CrossEntropyBackend,
{
    pub fn loss<T>(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<2, T, B>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_loss_no_reduction(prediction, target)
    }
}

impl<T, B> Loss<2, T, B> for CrossEntropy<reduction::NoReduction, B>
where
    T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    B: CrossEntropyBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<2, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_grad_no_reduction(prediction, target)
    }
}

impl<B> CrossEntropy<reduction::MeanBatch, B>
where
    B: CrossEntropyBackend,
{
    pub fn loss<T>(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<1, T, B>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_loss_mean_batch(prediction, target)
    }
}

impl<T, B> Loss<2, T, B> for CrossEntropy<reduction::MeanBatch, B>
where
    T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    B: CrossEntropyBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<2, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_grad_mean_batch(prediction, target)
    }
}

impl<B> CrossEntropy<reduction::MeanFeature, B>
where
    B: CrossEntropyBackend,
{
    pub fn loss<T>(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<1, T, B>
    where
        T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_loss_mean_feature(prediction, target)
    }
}

impl<T, B> Loss<2, T, B> for CrossEntropy<reduction::MeanFeature, B>
where
    T: DataType + LossyFromDataType<f32> + Ln + ops::Neg<Output = T>,
    B: CrossEntropyBackend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<2, T, B>,
        target: Tensor<2, T, B>,
    ) -> Tensor<2, T, B> {
        assert!(
            prediction.shape() == target.shape(),
            "CrossEntropy prediction {:?} and target {:?} have different shape",
            prediction.shape(),
            target.shape()
        );
        B::cross_entropy_grad_mean_feature(prediction, target)
    }
}
