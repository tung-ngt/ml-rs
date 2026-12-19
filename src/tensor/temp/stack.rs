use crate::{
    backend::tensor::stack::Stack,
    tensor::temp::{datatype::DataType, Tensor},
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
    use crate::{backend::cpu::CPU, temp_tensor, tensor::temp::Tensor};

    #[test]
    fn stack() {
        let a = temp_tensor!(3, 3, 2 => [
            0.0,0.0, 0.0,0.0, 0.0,0.0,
            0.0,0.0, 0.0,0.0, 0.0,0.0,
            0.0,0.0, 0.0,0.0, 0.0,0.0
        ]);

        let b = temp_tensor!(3, 3, 2 => [
            1.0,1.0, 1.0,1.0, 1.0,1.0,
            1.0,1.0, 1.0,1.0, 1.0,1.0,
            1.0,1.0, 1.0,1.0, 1.0,1.0
        ]);

        let c = Tensor::<3, _, CPU>::stack(&[a, b]);

        let d = temp_tensor!(2, 3, 3, 2 => [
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
