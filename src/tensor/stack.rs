use crate::{
    backend::tensor::stack::Stack,
    tensor::{datatype::DataType, Tensor},
};

impl<const IN_D: usize, T, B> Tensor<IN_D, T, B>
where
    T: DataType,
    B: Stack,
{
    /// Unfinised stacking
    pub fn stack<const OUT_D: usize>(tensors: &[Tensor<IN_D, T, B>]) -> Tensor<OUT_D, T, B> {
        B::stack(tensors)
    }
}

#[cfg(test)]
mod test {
    use crate::{backend::cpu::CPU, tensor, tensor::Tensor};

    #[test]
    fn stack() {
        let a = tensor!(3, 3, 2 => [
            0.0,0.0, 0.0,0.0, 0.0,0.0,
            0.0,0.0, 0.0,0.0, 0.0,0.0,
            0.0,0.0, 0.0,0.0, 0.0,0.0
        ]);

        let b = tensor!(3, 3, 2 => [
            1.0,1.0, 1.0,1.0, 1.0,1.0,
            1.0,1.0, 1.0,1.0, 1.0,1.0,
            1.0,1.0, 1.0,1.0, 1.0,1.0
        ]);

        let c = Tensor::<3, _, CPU>::stack(&[a, b]);

        let d = tensor!(2, 3, 3, 2 => [
            0.0,0.0, 0.0,0.0, 0.0,0.0,
            0.0,0.0, 0.0,0.0, 0.0,0.0,
            0.0,0.0, 0.0,0.0, 0.0,0.0,

            1.0,1.0, 1.0,1.0, 1.0,1.0,
            1.0,1.0, 1.0,1.0, 1.0,1.0,
            1.0,1.0, 1.0,1.0, 1.0,1.0
        ]);

        assert!(c == d);
    }
}
