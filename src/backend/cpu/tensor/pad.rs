use crate::{
    backend::{cpu::CPU, tensor::pad::Pad},
    tensor::temp::{
        datatype::DataType,
        pad::{pad2d_output_size, PaddingSize, PaddingType},
        Tensor,
    },
};

impl Pad for CPU {
    fn pad2d<T>(
        batch_inputs: &Tensor<4, T, Self>,
        padding_sizes: (PaddingSize, PaddingSize),
        padding_type: PaddingType<T>,
    ) -> Tensor<4, T, Self>
    where
        T: DataType,
    {
        let value = match padding_type {
            PaddingType::Zero => T::ZERO,
            PaddingType::Const(v) => v,
            PaddingType::Replicate => unimplemented!("Havent implemented replicate padding"),
        };

        let &[b, h, w, c] = batch_inputs.shape();
        let (top, _) = match padding_sizes.0 {
            PaddingSize::Same(p) => (p, p),
            PaddingSize::Diff(t, b) => (t, b),
        };

        let (left, _) = match padding_sizes.1 {
            PaddingSize::Same(p) => (p, p),
            PaddingSize::Diff(l, r) => (l, r),
        };

        let new_shape = pad2d_output_size(batch_inputs.shape(), padding_sizes);

        let mut data = vec![value; new_shape.iter().product()];

        for i in 0..b {
            for j in 0..h {
                for k in 0..w {
                    for l in 0..c {
                        let pad_j = j + top;
                        let pad_k = k + left;
                        let index = i * new_shape[1..].iter().product::<usize>()
                            + pad_j * new_shape[2..].iter().product::<usize>()
                            + pad_k * new_shape[3]
                            + l;
                        data[index] = batch_inputs[&[i, j, k, l]];
                    }
                }
            }
        }

        Tensor::<4, T, Self>::with_data(
            &new_shape,
            &Tensor::<4, T, Self>::get_strides(&new_shape),
            0,
            data.into(),
        )
    }
}
