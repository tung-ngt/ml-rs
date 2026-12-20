use std::ops;

use crate::{
    backend::{tensor::reshape::Reshape, AllOpsBackend, Backend},
    nn::{
        layers::{
            conv::{Conv2D, Conv2DGrad},
            flatten::{Flatten, FlattenGrad},
            leaky_relu::{LeakyReLU, LeakyReLUGrad},
            linear::{Linear, LinearGrad},
            max_pool::{MaxPool2D, MaxPool2DGrad},
            pad::{Pad2D, Pad2DGrad},
            prelu::{PReLU, PReLUGrad},
            relu::{ReLU, ReLUGrad},
            sigmoid::{Sigmoid, SigmoidGrad},
            softmax::{Softmax, SoftmaxGrad},
            stack::{Stack, StackGrad},
        },
        Backward, Forward, InputGrad, Optimizer, Update,
    },
    tensor::{
        datatype::{DataType, Exp, LossyFromDataType},
        Tensor,
    },
};

pub enum DynLayer<T, B>
where
    T: DataType,
    B: Backend,
{
    Conv2D(Conv2D<T, B>),
    Flatten2D(Flatten<2>),
    Flatten3D(Flatten<3>),
    Flatten4D(Flatten<4>),
    LeakyReLU(LeakyReLU<2, T, B>),
    Linear(Linear<T, B>),
    MaxPool2D(MaxPool2D<B>),
    Pad2D(Pad2D<T>),
    PReLU(PReLU<2, T, B>),
    ReLU(ReLU<2, T, B>),
    Sigmoid(Sigmoid<2, T, B>),
    Softmax(Softmax<T, B>),
    Stack(Stack<T, B>),
}

pub trait DynForward<T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B>;
}

pub trait DynBackward<T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B>;
}

impl<T, B> Forward<2, 2, T, B> for DynLayer<T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: AllOpsBackend,
{
    fn forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        match self {
            DynLayer::Conv2D(conv2d) => conv2d.dyn_forward(input),
            DynLayer::Flatten2D(flatten) => flatten.dyn_forward(input),
            DynLayer::Flatten3D(flatten) => flatten.dyn_forward(input),
            DynLayer::Flatten4D(flatten) => flatten.dyn_forward(input),
            DynLayer::LeakyReLU(leaky_relu) => leaky_relu.dyn_forward(input),
            DynLayer::Linear(linear) => linear.dyn_forward(input),
            DynLayer::MaxPool2D(max_pool) => max_pool.dyn_forward(input),
            DynLayer::Pad2D(pad) => pad.dyn_forward(input),
            DynLayer::PReLU(prelu) => prelu.dyn_forward(input),
            DynLayer::ReLU(relu) => relu.dyn_forward(input),
            DynLayer::Sigmoid(sigmoid) => sigmoid.dyn_forward(input),
            DynLayer::Softmax(softmax) => softmax.dyn_forward(input),
            DynLayer::Stack(stack) => stack.dyn_forward(input),
        }
    }
}

impl<T, B> Backward<2, 2, T, B> for DynLayer<T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: AllOpsBackend,
{
    type Grad = DynGrad<T, B>;
    fn backward(&self, next_grad: &Tensor<2, T, B>) -> Self::Grad {
        match self {
            DynLayer::Conv2D(conv2d) => conv2d.dyn_backward(next_grad),
            DynLayer::Flatten2D(flatten) => flatten.dyn_backward(next_grad),
            DynLayer::Flatten3D(flatten) => flatten.dyn_backward(next_grad),
            DynLayer::Flatten4D(flatten) => flatten.dyn_backward(next_grad),
            DynLayer::LeakyReLU(leaky_relu) => leaky_relu.dyn_backward(next_grad),
            DynLayer::Linear(linear) => linear.dyn_backward(next_grad),
            DynLayer::MaxPool2D(max_pool2d) => max_pool2d.dyn_backward(next_grad),
            DynLayer::Pad2D(pad2d) => pad2d.dyn_backward(next_grad),
            DynLayer::PReLU(prelu) => prelu.dyn_backward(next_grad),
            DynLayer::ReLU(relu) => relu.dyn_backward(next_grad),
            DynLayer::Sigmoid(sigmoid) => sigmoid.dyn_backward(next_grad),
            DynLayer::Softmax(softmax) => softmax.dyn_backward(next_grad),
            DynLayer::Stack(stack) => stack.dyn_backward(next_grad),
        }
    }
}

impl<T, B> Update<B> for DynLayer<T, B>
where
    T: DataType + LossyFromDataType<f32>,
    B: Backend,
{
    type Grad = DynGrad<T, B>;
    fn update<O>(&mut self, optimizer: &mut O, grad: &Self::Grad)
    where
        O: Optimizer<B>,
    {
        match (self, grad) {
            (DynLayer::Conv2D(conv2d), DynGrad::Conv2D(grad)) => conv2d.update(optimizer, grad),
            (DynLayer::Flatten2D(_), _) => {}
            (DynLayer::Flatten3D(_), _) => {}
            (DynLayer::Flatten4D(_), _) => {}
            (DynLayer::LeakyReLU(_), _) => {}
            (DynLayer::Linear(linear), DynGrad::Linear(grad)) => linear.update(optimizer, grad),
            (DynLayer::MaxPool2D(_), _) => {}
            (DynLayer::Pad2D(_), _) => {}
            (DynLayer::PReLU(prelu), DynGrad::PReLU(grad)) => prelu.update(optimizer, grad),
            (DynLayer::ReLU(_), _) => {}
            (DynLayer::Sigmoid(_), _) => {}
            (DynLayer::Softmax(_), _) => {}
            _ => {}
        }
    }
}

pub enum DynGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    Conv2D(Conv2DGrad<T, B>),
    Flatten2D(FlattenGrad<2, T, B>),
    Flatten3D(FlattenGrad<3, T, B>),
    Flatten4D(FlattenGrad<4, T, B>),
    LeakyReLU(LeakyReLUGrad<2, T, B>),
    Linear(LinearGrad<T, B>),
    MaxPool2D(MaxPool2DGrad<T, B>),
    Pad2D(Pad2DGrad<T, B>),
    PReLU(PReLUGrad<2, T, B>),
    ReLU(ReLUGrad<2, T, B>),
    Sigmoid(SigmoidGrad<2, T, B>),
    Softmax(SoftmaxGrad<T, B>),
    Stack(StackGrad<T, B>),
}

pub trait DynInputGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_input(&self) -> Tensor<2, T, B>;
}

impl<T, B> InputGrad<2, T, B> for DynGrad<T, B>
where
    T: DataType,
    B: Reshape,
{
    fn input(&self) -> Tensor<2, T, B> {
        match self {
            DynGrad::Conv2D(conv2d_grad) => conv2d_grad.dyn_input(),
            DynGrad::Flatten2D(flatten_grad) => flatten_grad.dyn_input(),
            DynGrad::Flatten3D(flatten_grad) => flatten_grad.dyn_input(),
            DynGrad::Flatten4D(flatten_grad) => flatten_grad.dyn_input(),
            DynGrad::LeakyReLU(leaky_relu_grad) => leaky_relu_grad.dyn_input(),
            DynGrad::Linear(linear_grad) => linear_grad.dyn_input(),
            DynGrad::MaxPool2D(max_pool2d_grad) => max_pool2d_grad.dyn_input(),
            DynGrad::Pad2D(pad2d_grad) => pad2d_grad.dyn_input(),
            DynGrad::PReLU(prelu_grad) => prelu_grad.dyn_input(),
            DynGrad::ReLU(relu_grad) => relu_grad.dyn_input(),
            DynGrad::Sigmoid(sigmoid_grad) => sigmoid_grad.dyn_input(),
            DynGrad::Softmax(softmax_grad) => softmax_grad.dyn_input(),
            DynGrad::Stack(stack_grad) => stack_grad.dyn_input(),
        }
    }
}
