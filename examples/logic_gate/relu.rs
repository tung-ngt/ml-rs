use ml_rs::{
    backend::{tensor::math_ops::MathOps, Backend},
    nn::{
        layers::{
            linear::{Linear, LinearGrad},
            relu::ReLU,
        },
        Backward, Forward, InputGrad, Optimizer, Update,
    },
    tensor::{
        datatype::{DataType, LossyFromDataType},
        Tensor,
    },
};

pub struct ReLUModel<T, B>
where
    T: DataType,
    B: Backend,
{
    pub lin1: Linear<T, B>,
    pub relu1: ReLU<2, T, B>,
    pub lin2: Option<Linear<T, B>>,
    pub relu2: Option<ReLU<2, T, B>>,
    pub two_layers: bool,
}

impl<T, B> ReLUModel<T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn new(in_features: usize, out_features: usize, two_layers: bool) -> Self {
        Self {
            lin1: Linear::new(
                in_features,
                if two_layers {
                    in_features
                } else {
                    out_features
                },
            ),
            relu1: ReLU::default(),
            lin2: if two_layers {
                Some(Linear::new(in_features, out_features))
            } else {
                None
            },
            relu2: if two_layers {
                Some(ReLU::default())
            } else {
                None
            },
            two_layers,
        }
    }

    pub fn random<G>(
        in_features: usize,
        out_features: usize,
        two_layers: bool,
        random_generator: &mut G,
    ) -> Self
    where
        G: FnMut() -> T,
    {
        Self {
            lin1: Linear::random_init(
                in_features,
                if two_layers {
                    in_features
                } else {
                    out_features
                },
                random_generator,
            ),
            relu1: ReLU::default(),
            lin2: if two_layers {
                Some(Linear::random_init(
                    in_features,
                    out_features,
                    random_generator,
                ))
            } else {
                None
            },
            relu2: if two_layers {
                Some(ReLU::default())
            } else {
                None
            },
            two_layers,
        }
    }
}

impl<T, B> Forward<2, 2, T, B> for ReLUModel<T, B>
where
    T: DataType,
    B: MathOps,
{
    fn forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        let x = self.lin1.forward(input);
        let x = self.relu1.forward(&x);
        if !self.two_layers {
            return x;
        }
        let x = self.lin2.as_mut().unwrap().forward(&x);
        self.relu2.as_mut().unwrap().forward(&x)
    }
}

pub struct ReLUModelGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    pub lin1: LinearGrad<T, B>,
    pub lin2: Option<LinearGrad<T, B>>,
}

impl<T, B> InputGrad<2, T, B> for ReLUModelGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<2, T, B> {
        self.lin1.input().clone()
    }
}

impl<T, B> Backward<2, 2, T, B> for ReLUModel<T, B>
where
    T: DataType,
    B: MathOps,
{
    type Grad = ReLUModelGrad<T, B>;
    fn backward(&self, next_grad: &Tensor<2, T, B>) -> Self::Grad {
        if self.two_layers {
            let relu2_grad = self.relu2.as_ref().unwrap().backward(next_grad);
            let lin2_grad = self.lin2.as_ref().unwrap().backward(&relu2_grad.input());

            let relu1_grad = self.relu1.backward(&lin2_grad.input());
            let lin1_grad = self.lin1.backward(&relu1_grad.input());
            Self::Grad {
                lin1: lin1_grad,
                lin2: Some(lin2_grad),
            }
        } else {
            let relu1_grad = self.relu1.backward(next_grad);
            let lin1_grad = self.lin1.backward(&relu1_grad.input());
            Self::Grad {
                lin1: lin1_grad,
                lin2: None,
            }
        }
    }
}

impl<T, B> Update<B> for ReLUModel<T, B>
where
    T: DataType + LossyFromDataType<f32>,
    B: Backend,
{
    type Grad = ReLUModelGrad<T, B>;
    fn update<O>(&mut self, optimizer: &mut O, grad: &Self::Grad)
    where
        O: Optimizer<B>,
    {
        if self.two_layers {
            self.lin2
                .as_mut()
                .unwrap()
                .update(optimizer, grad.lin2.as_ref().unwrap());
        }
        self.lin1.update(optimizer, &grad.lin1);
    }
}
