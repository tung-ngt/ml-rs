use crate::{
    backend::{cpu::CPU, tensor::upsample::Upsample},
    tensor::{
        datatype::DataType, tensor_struct::get_strides, upsample::dilate_output_shape, Tensor,
    },
};

impl Upsample for CPU {
    #![allow(non_snake_case)]
    fn dilate2d<T>(
        batch_inputs: &Tensor<4, T, Self>,
        dilations: (usize, usize),
    ) -> Tensor<4, T, Self>
    where
        T: DataType,
    {
        let dilate_shape = dilate_output_shape(batch_inputs.shape(), dilations);
        let dilate_strides = get_strides(&dilate_shape);
        let mut data = vec![T::ZERO; dilate_shape.iter().product()];

        let &[B, H, W, C] = batch_inputs.shape();

        for b in 0..B {
            for h in 0..H {
                for w in 0..W {
                    for c in 0..C {
                        let i = h * dilations.0;
                        let j = w * dilations.1;

                        data[b * dilate_strides[0]
                            + i * dilate_strides[1]
                            + j * dilate_strides[2]
                            + c * dilate_strides[3]] = batch_inputs[&[b, h, w, c]];
                    }
                }
            }
        }

        Tensor::with_data(&dilate_shape, &dilate_strides, 0, data.into())
    }
}
