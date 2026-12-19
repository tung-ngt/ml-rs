use std::ops;

use crate::{
    backend::Backend,
    tensor::temp::{
        datatype::{DataType, FromDataType, One, Zero},
        Tensor,
    },
};

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Add<Output = T> + Default,
    B: Backend,
{
    pub fn add(&self, b_tensor: &Self) -> Self {
        let a_tensor = self;
        let a_shape = a_tensor.shape();
        let b_shape = b_tensor.shape();

        assert!(
            a_shape == b_shape,
            "Cannot add tensor {a_shape:?} with tensor {b_shape:?}"
        );

        B::add(a_tensor, b_tensor)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Sub<Output = T> + Default,
    B: Backend,
{
    pub fn sub(&self, b_tensor: &Self) -> Self {
        let a_tensor = self;
        let a_shape = a_tensor.shape();
        let b_shape = b_tensor.shape();

        assert!(
            a_shape == b_shape,
            "Cannot sub tensor {a_shape:?} with tensor {b_shape:?}"
        );

        B::sub(a_tensor, b_tensor)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Mul<Output = T> + Default,
    B: Backend,
{
    pub fn mul_elem(&self, b_tensor: &Self) -> Self {
        let a_tensor = self;
        let a_shape = a_tensor.shape();
        let b_shape = b_tensor.shape();

        assert!(
            a_shape == b_shape,
            "Cannot mul tensor {a_shape:?} with tensor {b_shape:?}"
        );

        B::mul_elem(a_tensor, b_tensor)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Div<Output = T> + Default,
    B: Backend,
{
    pub fn div_elem(&self, b_tensor: &Self) -> Self {
        let a_tensor = self;
        let a_shape = a_tensor.shape();
        let b_shape = b_tensor.shape();

        assert!(
            a_shape == b_shape,
            "Cannot div tensor {a_shape:?} with tensor {b_shape:?}"
        );

        B::div_elem(a_tensor, b_tensor)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + PartialEq,
    B: Backend,
{
    pub fn equals(&self, b_tensor: &Self) -> bool {
        let a_tensor = self;
        let a_shape = a_tensor.shape();
        let b_shape = b_tensor.shape();

        if a_shape != b_shape {
            return false;
        };

        B::equals(a_tensor, b_tensor)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Mul<Output = T> + Default,
    B: Backend,
{
    pub fn scale(&self, scaler: T) -> Self {
        B::scale(self, scaler)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Add<Output = T> + Default,
    B: Backend,
{
    pub fn add_value(&self, value: T) -> Self {
        B::add_value(self, value)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Sub<Output = T> + Default,
    B: Backend,
{
    pub fn value_sub(value: T, tensor: &Self) -> Self {
        B::value_sub(value, tensor)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Div<Output = T> + Default,
    B: Backend,
{
    pub fn value_div(value: T, tensor: &Self) -> Self {
        B::value_div(value, tensor)
    }
}

impl<const D: usize, B> Tensor<D, f32, B>
where
    B: Backend,
{
    pub fn powf(&self, value: f32) -> Self {
        B::powf(self, value)
    }

    pub fn powi(&self, value: i32) -> Self {
        B::powi(self, value)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + Default,
    B: Backend,
{
    pub fn apply<M>(&self, map: M) -> Self
    where
        M: Fn(T) -> T,
    {
        B::apply(self, map)
    }

    pub fn apply_mut<M>(&self, map: M) -> Self
    where
        M: FnMut(T) -> T,
    {
        B::apply_mut(self, map)
    }

    pub fn transpose(&self, new_dims: &[usize; D]) -> Self {
        B::transpose(self, new_dims)
    }
}
impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + Zero + ops::Add<Output = T>,
    B: Backend,
{
    pub fn sum(&self) -> T {
        B::sum(self)
    }
}
impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + FromDataType<usize>,
    B: Backend,
{
    pub fn mean(&self) -> T {
        B::mean(self)
    }
}
impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + Zero + ops::Neg<Output = T> + FromDataType<usize>,
    B: Backend,
{
    pub fn var(&self) -> T {
        B::var(self)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + ops::Add<Output = T> + Default,
    B: Backend,
{
    pub fn sum_dim(&self, dim: usize) -> Self {
        B::sum_dim(self, dim)
    }
}

impl<T, B> Tensor<2, T, B>
where
    T: DataType + ops::Add<Output = T> + ops::Mul<Output = T> + Default,
    B: Backend,
{
    pub fn row_add(&self, vector: &Tensor<1, T, B>) -> Tensor<2, T, B> {
        let matrix = self;
        let &[rows, cols] = matrix.shape();
        let &[vector_size] = vector.shape();

        assert!(
            cols == vector_size,
            "Cannot add row matrix {}x{} with vector ({},)",
            rows,
            cols,
            vector_size
        );

        B::row_add(matrix, vector)
    }

    pub fn col_add(&self, vector: &Tensor<1, T, B>) -> Tensor<2, T, B> {
        let matrix = self;
        let &[rows, cols] = matrix.shape();
        let &[vector_size] = vector.shape();

        assert!(
            rows == vector_size,
            "Cannot add col matrix {}x{} with vector ({},)",
            rows,
            cols,
            vector_size
        );

        B::col_add(matrix, vector)
    }

    pub fn row_mul(&self, vector: &Tensor<1, T, B>) -> Tensor<2, T, B> {
        let matrix = self;
        let &[rows, cols] = matrix.shape();
        let &[vector_size] = vector.shape();

        assert!(
            cols == vector_size,
            "Cannot mul row matrix {}x{} with vector ({},)",
            rows,
            cols,
            vector_size
        );

        B::row_mul(matrix, vector)
    }

    pub fn col_mul(&self, vector: &Tensor<1, T, B>) -> Tensor<2, T, B> {
        let matrix = self;
        let &[rows, cols] = matrix.shape();
        let &[vector_size] = vector.shape();

        assert!(
            rows == vector_size,
            "Cannot mul col matrix {}x{} with vector ({},)",
            rows,
            cols,
            vector_size
        );

        B::col_mul(matrix, vector)
    }
}

impl<T, B> Tensor<1, T, B>
where
    T: DataType + ops::Mul<Output = T> + ops::Add<Output = T> + Default,
    B: Backend,
{
    pub fn dot(&self, b_vector: &Tensor<1, T, B>) -> Tensor<1, T, B> {
        let a_vector = self;
        let &[a_size] = self.shape();
        let &[b_size] = b_vector.shape();

        assert!(
            a_size == b_size,
            "Cannot dot vector ({},) with vector ({},)",
            a_size,
            b_size
        );

        B::dot(a_vector, b_vector)
    }

    pub fn to_diag(&self) -> Tensor<2, T, B> {
        B::to_diag(self)
    }
}

impl<T, B> Tensor<2, T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn matmul(&self, b_matrix: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        let a_matrix = self;
        let &[_a_rows, a_cols] = a_matrix.shape();
        let &[b_rows, _b_cols] = b_matrix.shape();

        assert!(
            a_cols == b_rows,
            "Cannot dot a_cols {} must equals b_rows {}",
            a_cols,
            b_rows
        );

        B::matmul(a_matrix, b_matrix)
    }

    pub fn t(&self) -> Tensor<2, T, B> {
        B::t(self)
    }

    pub fn sum_row(&self) -> Tensor<1, T, B> {
        B::sum_row(self)
    }

    pub fn sum_col(&self) -> Tensor<1, T, B> {
        B::sum_col(self)
    }

    pub fn max_col(&self) -> (Tensor<1, T, B>, Tensor<1, usize, B>) {
        B::max_col(self)
    }

    pub fn max_row(&self) -> (Tensor<1, T, B>, Tensor<1, usize, B>) {
        B::max_row(self)
    }

    pub fn min_col(&self) -> (Tensor<1, T, B>, Tensor<1, usize, B>) {
        B::min_col(self)
    }

    pub fn min_row(&self) -> (Tensor<1, T, B>, Tensor<1, usize, B>) {
        B::min_row(self)
    }
}

impl<T, B> Tensor<3, T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn batch_matmul(&self, b_matrix: &Tensor<2, T, B>) -> Tensor<3, T, B> {
        let batch_matrices = self;
        let &[_batch, _a_rows, a_cols] = batch_matrices.shape();
        let &[b_rows, _b_cols] = b_matrix.shape();

        assert!(
            a_cols == b_rows,
            "Cannot dot a_cols {} must equals b_rows {}",
            a_cols,
            b_rows
        );

        B::batch_matmul(batch_matrices, b_matrix)
    }
}

impl<T, B> ops::Mul for &Tensor<2, T, B>
where
    T: DataType,
    B: Backend,
{
    type Output = Tensor<2, T, B>;
    fn mul(self, b_tensor: Self) -> Self::Output {
        Tensor::<2, T, B>::matmul(self, b_tensor)
    }
}

impl<T, B> ops::Mul for &Tensor<1, T, B>
where
    T: DataType + ops::Mul<Output = T> + ops::Add<Output = T> + Default,
    B: Backend,
{
    type Output = Tensor<1, T, B>;
    fn mul(self, b_vector: Self) -> Self::Output {
        Tensor::<1, T, B>::dot(self, b_vector)
    }
}

impl<const D: usize, T, B> ops::Add for &Tensor<D, T, B>
where
    T: DataType + ops::Add<Output = T> + Default,
    B: Backend,
{
    type Output = Tensor<D, T, B>;
    fn add(self, b_tensor: Self) -> Self::Output {
        Tensor::add(self, b_tensor)
    }
}

impl<const D: usize, T, B> ops::Sub for &Tensor<D, T, B>
where
    T: DataType + ops::Sub<Output = T> + Default,
    B: Backend,
{
    type Output = Tensor<D, T, B>;
    fn sub(self, b_tensor: Self) -> Self::Output {
        Tensor::sub(self, b_tensor)
    }
}

impl<const D: usize, T, B> ops::Mul<T> for &Tensor<D, T, B>
where
    T: DataType + ops::Mul<Output = T> + Default,
    B: Backend,
{
    type Output = Tensor<D, T, B>;
    fn mul(self, scaler: T) -> Self::Output {
        Tensor::scale(self, scaler)
    }
}

impl<const D: usize, T, B> ops::Div<T> for &Tensor<D, T, B>
where
    T: DataType + One + ops::Div<Output = T> + ops::Mul<Output = T> + Default,
    B: Backend,
{
    type Output = Tensor<D, T, B>;
    fn div(self, scaler: T) -> Self::Output {
        Tensor::scale(self, T::ONE / scaler)
    }
}

impl<const D: usize, T, B> ops::Add<T> for &Tensor<D, T, B>
where
    T: DataType + ops::Add<Output = T> + Default,
    B: Backend,
{
    type Output = Tensor<D, T, B>;
    fn add(self, value: T) -> Self::Output {
        Tensor::add_value(self, value)
    }
}

impl<const D: usize, T, B> ops::Sub<T> for &Tensor<D, T, B>
where
    T: DataType + ops::Neg<Output = T> + ops::Add<Output = T> + Default,
    B: Backend,
{
    type Output = Tensor<D, T, B>;
    fn sub(self, value: T) -> Self::Output {
        Tensor::add_value(self, -value)
    }
}

impl<const D: usize, B> ops::BitXor<f32> for &Tensor<D, f32, B>
where
    B: Backend,
{
    type Output = Tensor<D, f32, B>;
    fn bitxor(self, value: f32) -> Self::Output {
        Tensor::powf(self, value)
    }
}

impl<const D: usize, B> ops::BitXor<i32> for &Tensor<D, f32, B>
where
    B: Backend,
{
    type Output = Tensor<D, f32, B>;
    fn bitxor(self, value: i32) -> Self::Output {
        Tensor::powi(self, value)
    }
}

impl<const D: usize, T, B> PartialEq for Tensor<D, T, B>
where
    T: DataType + PartialEq,
    B: Backend,
{
    fn eq(&self, other: &Self) -> bool {
        Tensor::equals(self, other)
    }
}

#[cfg(test)]
mod tensor_ops_tests {
    use core::f32;
    use std::sync::Arc;

    use crate::tensor::Tensor;

    #[test]
    fn test_eq() {
        let shape = [4, 5, 6];
        let a = Tensor::new(&shape);
        let b = Tensor::filled(&shape, 123f32);
        let c = Tensor::filled(&shape, -3f32);
        let d = Tensor::filled(&shape, f32::NAN);
        assert!(a != b);
        assert!(a != c);
        assert!(b != c);
        assert!(a == a);
        assert!(b == b);
        assert!(c == c);
        assert!(a != d);
        assert!(d != d);
    }

    #[test]
    fn add_tensors() {
        let shape = [5, 5, 5];
        let a = Tensor::filled(&shape, 1f32);
        let b = Tensor::filled(&shape, 9f32);
        let expected = Tensor::filled(&shape, 10f32);
        let c = &a + &b;
        assert!(expected == c);
    }

    #[test]
    fn sub_tensors() {
        let shape = [5, 5, 5];
        let a = Tensor::filled(&shape, 1f32);
        let b = Tensor::filled(&shape, 9f32);
        let expected = Tensor::filled(&shape, -8f32);
        let c = &a - &b;
        assert!(expected == c);
    }

    #[test]
    fn mul_elem_tensors() {
        let shape = [5, 5, 5];
        let a = Tensor::filled(&shape, -2f32);
        let b = Tensor::filled(&shape, 3f32);
        let expected = Tensor::filled(&shape, -6f32);
        let c = a.mul_elem(&b);
        assert!(expected == c);
    }

    #[test]
    fn div_elem_tensors() {
        let shape = [5, 5, 5];
        let a = Tensor::filled(&shape, -9f32);
        let b = Tensor::filled(&shape, 3f32);
        let expected = Tensor::filled(&shape, -3f32);
        let c = a.div_elem(&b);
        assert!(expected == c);
    }

    #[test]
    fn scale_tensors() {
        let shape = [3, 10, 2];
        let a = Tensor::filled(&shape, 1f32);
        let expected = Tensor::filled(&shape, 6f32);
        let c = &a * 6f32;
        assert!(expected == c);
    }

    #[test]
    fn add_value_tensors() {
        let shape = [3, 10, 2];
        let a = Tensor::filled(&shape, 1f32);
        let expected = Tensor::filled(&shape, 3f32);
        let c = &a + 2f32;
        assert!(expected == c);
    }

    #[test]
    fn value_sub_tensors() {
        let shape = [3, 10, 2];
        let a = Tensor::filled(&shape, 1f32);
        let expected = Tensor::filled(&shape, -2f32);
        let c = &a - 3f32;
        assert!(expected == c);
    }

    #[test]
    fn powi_tensors() {
        let shape = [3, 10, 2];
        let a = Tensor::filled(&shape, 2f32);
        let expected = Tensor::filled(&shape, 8f32);
        let c = &a ^ 3;
        assert!(expected == c);
    }

    #[test]
    fn powf_tensors() {
        let shape = [3, 10, 2];
        let a = Tensor::filled(&shape, 4f32);
        let expected = Tensor::filled(&shape, 2f32);
        let c = &a ^ 0.5;
        assert!(expected == c);
    }

    #[test]
    fn apply_tensors() {
        let a = Tensor::new_vector(10);
        let b = a.apply(|_| 20f32);

        for i in 0..10 {
            assert!(b[i] == 20f32);
        }
    }

    #[rustfmt::skip]
    #[test]
    fn transpose_tensors() {
        let shape_012 = [2, 3, 4];
        let shape_021 = [2, 4, 3];
        let shape_201 = [4, 2, 3];
        let shape_210 = [4, 3, 2];
        let shape_120 = [3, 4, 2];
        let shape_102 = [3, 2, 4];

        let data_012 = vec![
            1.0, 2.0, 3.0, 4.0,
            1.0, 2.0, 3.0, 4.0,
            1.0, 2.0, 3.0, 4.0,

            -1.0, -2.0, -3.0, -4.0,
            -1.0, -2.0, -3.0, -4.0,
            -1.0, -2.0, -3.0, -4.0
        ];
        let data_021 = vec![
            1.0, 1.0, 1.0,
            2.0, 2.0, 2.0,
            3.0, 3.0, 3.0, 
            4.0, 4.0, 4.0,

            -1.0, -1.0, -1.0,
            -2.0, -2.0, -2.0,
            -3.0, -3.0, -3.0, 
            -4.0, -4.0, -4.0,
        ];
        let data_201 = vec![
            1.0, 1.0, 1.0,
            -1.0, -1.0, -1.0,

            2.0, 2.0, 2.0,
            -2.0, -2.0, -2.0,

            3.0, 3.0, 3.0, 
            -3.0, -3.0, -3.0, 

            4.0, 4.0, 4.0,
            -4.0, -4.0, -4.0,
        ];
        let data_210 = vec![
            1.0, -1.0,
            1.0, -1.0,
            1.0, -1.0,

            2.0, -2.0,
            2.0, -2.0,
            2.0, -2.0,

            3.0, -3.0,
            3.0, -3.0,
            3.0, -3.0,

            4.0, -4.0,
            4.0, -4.0,
            4.0, -4.0,
        ];
        let data_120 = vec![
            1.0, -1.0, 
            2.0, -2.0, 
            3.0, -3.0, 
            4.0, -4.0, 

            1.0, -1.0, 
            2.0, -2.0, 
            3.0, -3.0, 
            4.0, -4.0, 

            1.0, -1.0, 
            2.0, -2.0, 
            3.0, -3.0, 
            4.0, -4.0, 
        ];
        let data_102 = vec![
            1.0, 2.0, 3.0, 4.0,
            -1.0, -2.0, -3.0, -4.0,

            1.0, 2.0, 3.0, 4.0,
            -1.0, -2.0, -3.0, -4.0,

            1.0, 2.0, 3.0, 4.0,
            -1.0, -2.0, -3.0, -4.0,
        ];
    
        let a_012 = Tensor::with_data(&shape_012, &Tensor::get_strides(&shape_012), 0, Arc::from(data_012));
        let a_021 = Tensor::with_data(&shape_021, &Tensor::get_strides(&shape_021), 0, Arc::from(data_021));
        let a_201 = Tensor::with_data(&shape_201, &Tensor::get_strides(&shape_201), 0, Arc::from(data_201));
        let a_210 = Tensor::with_data(&shape_210, &Tensor::get_strides(&shape_210), 0, Arc::from(data_210));
        let a_120 = Tensor::with_data(&shape_120, &Tensor::get_strides(&shape_120), 0, Arc::from(data_120));
        let a_102 = Tensor::with_data(&shape_102, &Tensor::get_strides(&shape_102), 0, Arc::from(data_102));

        assert!(a_012.transpose(&[0, 2, 1]) == a_021);
        assert!(a_012.transpose(&[2, 0, 1]) == a_201);
        assert!(a_012.transpose(&[2, 1, 0]) == a_210);
        assert!(a_012.transpose(&[1, 2, 0]) == a_120);
        assert!(a_012.transpose(&[1, 0, 2]) == a_102);

        assert!(a_012.transpose(&[0, 2, 1]).shape() == &shape_021);
        assert!(a_012.transpose(&[2, 0, 1]).shape() == &shape_201);
        assert!(a_012.transpose(&[2, 1, 0]).shape() == &shape_210);
        assert!(a_012.transpose(&[1, 2, 0]).shape() == &shape_120);
        assert!(a_012.transpose(&[1, 0, 2]).shape() == &shape_102);
    }

    #[test]
    fn apply_mut_tensors() {
        let a = Tensor::vector_filled(10, 1f32);
        let mut count = -1f32;
        let b = a.apply_mut(|x| {
            count += 1f32;
            x + count
        });

        for i in 0..10 {
            assert!(b[i] == (i as f32 + 1f32));
        }
    }

    #[test]
    fn dot_matrix() {
        let i = Tensor::identity(3);
        let a = Tensor::matrix_filled(3, 3, 3f32);
        let b = &i * &a;
        let c = &a * &i;
        let d = Tensor::matrix_filled(3, 2, 3f32);
        let e = &a * &d;
        let f = Tensor::matrix_filled(3, 2, 27f32);
        assert!(a == b);
        assert!(a == c);
        assert!(b == c);
        assert!(e == f);
    }

    #[rustfmt::skip]
    #[test]
    fn transpose_matrix() {
        let rows = 3;
        let cols = 2;
        let data = vec![
            1.0, 2.0,
            3.0, 3.0,
            5.0, 6.0
        ];
        let tranposed_data = vec![
            1.0, 3.0, 5.0,
            2.0, 3.0, 6.0
        ];

        let a = Tensor::matrix_with_data(rows, cols, &[2, 1], 0, Arc::from(data));
        let b = Tensor::matrix_with_data(cols, rows, &[3, 1], 0, Arc::from(tranposed_data));
        assert!(a.t() == b);
        assert!(a == b.t());
    }
}
