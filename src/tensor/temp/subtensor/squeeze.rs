use crate::{
    backend::tensor::subtensor::SubTensor,
    tensor::temp::{datatype::DataType, Tensor},
};

impl<T, B> Tensor<2, T, B>
where
    T: DataType,
    B: SubTensor,
{
    pub fn squeeze(&self, removed_dim: usize) -> Tensor<1, T, B> {
        assert!(
            removed_dim < 2,
            "Cannot squeeze dim {} for matrix {:?}",
            removed_dim,
            self.shape()
        );
        B::squeeze_2d(self, removed_dim)
    }
}

impl<T, B> Tensor<3, T, B>
where
    T: DataType,
    B: SubTensor,
{
    pub fn squeeze(&self, removed_dim: usize) -> Tensor<2, T, B> {
        assert!(
            removed_dim < 3,
            "Cannot squeeze dim {} for tensor {:?}",
            removed_dim,
            self.shape()
        );

        B::squeeze_3d(self, removed_dim)
    }
}

impl<T, B> Tensor<4, T, B>
where
    T: DataType,
    B: SubTensor,
{
    pub fn squeeze(&self, removed_dim: usize) -> Tensor<3, T, B> {
        assert!(
            removed_dim < 4,
            "Cannot squeeze dim {} for tensor {:?}",
            removed_dim,
            self.shape()
        );
        B::squeeze_4d(self, removed_dim)
    }
}

#[cfg(test)]
mod tensor_squeeze_tests {
    use crate::{backend::cpu::CPU, temp_tensor, tensor::temp::Tensor};

    #[test]
    fn matrix() {
        let a: Tensor<_, _, CPU> = temp_tensor!(2 => [1.0, 2.0]);
        let b = temp_tensor!(1, 2 => [[1.0, 2.0]]);
        let c = temp_tensor!(2, 1 => [
            [1.0],
            [2.0]
        ]);

        assert!(b.squeeze(0) == a);
        assert!(c.squeeze(1) == a);
    }

    #[test]
    fn tensor_3d() {
        let a: Tensor<_, _, CPU> = temp_tensor!(2, 2 => [
            [1.0, 2.0],
            [3.0, 4.0]
        ]);
        let b = temp_tensor!(1, 2, 2 => [[
            [1.0, 2.0],
            [3.0, 4.0]
        ]]);

        let c = temp_tensor!(2, 1, 2 => [
            [[1.0, 2.0]],
            [[3.0, 4.0]]
        ]);

        let d = temp_tensor!(2, 2, 1 => [
            [[1.0], [2.0]],
            [[3.0], [4.0]]
        ]);

        assert!(b.squeeze(0) == a);
        assert!(c.squeeze(1) == a);
        assert!(d.squeeze(2) == a);
    }

    #[test]
    fn tensor_4d() {
        let a: Tensor<_, _, CPU> = temp_tensor!(3, 2, 2 => [
            [
                [1.0, 1.0],
                [1.0, 1.0]
            ],
            [
                [2.0, 2.0],
                [2.0, 2.0]
            ],
            [
                [3.0, 3.0],
                [3.0, 3.0]
            ]
        ]);
        let b = temp_tensor!(1, 3, 2, 2 => [[
            [
                [1.0, 1.0],
                [1.0, 1.0]
            ],
            [
                [2.0, 2.0],
                [2.0, 2.0]
            ],
            [
                [3.0, 3.0],
                [3.0, 3.0]
            ]
        ]]);
        let c = temp_tensor!(3, 1, 2, 2 => [
            [[
                [1.0, 1.0],
                [1.0, 1.0]
            ]],
            [[
                [2.0, 2.0],
                [2.0, 2.0]
            ]],
            [[
                [3.0, 3.0],
                [3.0, 3.0]
            ]]
        ]);
        let d = temp_tensor!(3, 2, 1, 2 => [
            [
                [[1.0, 1.0]],
                [[1.0, 1.0]]
            ],
            [
                [[2.0, 2.0]],
                [[2.0, 2.0]]
            ],
            [
                [[3.0, 3.0]],
                [[3.0, 3.0]]
            ]
        ]);

        let e = temp_tensor!(3, 2, 2, 1 => [
            [
                [[1.0], [1.0]],
                [[1.0], [1.0]]
            ],
            [
                [[2.0], [2.0]],
                [[2.0], [2.0]]
            ],
            [
                [[3.0], [3.0]],
                [[3.0], [3.0]]
            ]
        ]);

        assert!(b.squeeze(0) == a);
        assert!(c.squeeze(1) == a);
        assert!(d.squeeze(2) == a);
        assert!(e.squeeze(3) == a);
    }
}
