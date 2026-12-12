use std::{ops, sync::Arc};

use crate::{
    backend::{
        device_tensor::{
            DeviceTensor, DeviceTensorDefault, DeviceTensorIdentity, DeviceTensorOne,
            DeviceTensorZero,
        },
        to_backend::ToBackEnd,
        Backend,
    },
    tensor::temp::datatype::{DataType, FromDataType, LossyFromDataType, One, Zero},
};

pub struct Tensor<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    pub(crate) storage: B::DeviceTensor<T>,
    pub(crate) device: B::Device,
    pub(crate) offset: usize,
    pub(crate) strides: [usize; D],
    pub(crate) shape: [usize; D],
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn get_strides(shape: &[usize; D]) -> [usize; D] {
        let mut strides = [1usize; D];
        for (i, s) in shape.iter().enumerate().skip(1).rev() {
            strides[i - 1] = strides[i] * s;
        }
        strides
    }

    pub fn flat_to_nd_index(flat_index: usize, shape: &[usize; D]) -> [usize; D] {
        let strides = Self::get_strides(shape);
        let mut nd_index = [0; D];
        let mut remaining = flat_index;
        for (d, dim) in strides.iter().enumerate() {
            nd_index[d] = remaining / dim;
            remaining %= dim;
        }
        assert!(
            remaining == 0,
            "Failed mapping flat_index {} to multidimentional index with strides: {:?}",
            flat_index,
            strides
        );
        nd_index
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn no_elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn shape(&self) -> &[usize; D] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize; D] {
        &self.strides
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn device(&self) -> B::Device {
        self.device
    }

    //pub(super) fn data(&self) -> Arc<[f32]> {
    //    Arc::clone(&self.data)
    //}
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn add(&self, other: &Self) {
        B::add(self, other)
    }

    pub fn to<TargetBackend>(
        &self,
        target_device: &TargetBackend::Device,
    ) -> Tensor<D, T, TargetBackend>
    where
        TargetBackend: Backend,
        B: ToBackEnd<TargetBackend>,
    {
        ToBackEnd::to(self, target_device)
    }

    pub fn cast<OutType>(&self) -> Tensor<D, OutType, B>
    where
        OutType: DataType + FromDataType<T>,
    {
        B::cast(self)
    }

    pub fn cast_lossy<OutType>(&self) -> Tensor<D, OutType, B>
    where
        OutType: DataType + LossyFromDataType<T>,
    {
        B::cast_lossy(self)
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + Default,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorDefault<T>,
{
    pub fn default(shape: &[usize; D]) -> Self {
        let mut size = shape[0];
        for (i, s) in shape.iter().skip(1).enumerate() {
            assert!(*s > 0, "All dimension must > 0. Dimension {} == {}", i, s);
            size *= s;
        }
        assert!(size > 0, "Number of dimensions must be greater than 0");

        Tensor {
            storage: B::DeviceTensor::default(size),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(shape),
            shape: *shape,
        }
    }

    pub fn empty() -> Self {
        let strides = [1; D];
        let shape = [1; D];
        Tensor {
            storage: B::DeviceTensor::empty(),
            device: B::Device::default(),
            offset: 0,
            strides,
            shape,
        }
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + Zero,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorZero<T>,
{
    pub fn zeros(shape: &[usize; D]) -> Self {
        let mut size = shape[0];
        for (i, s) in shape.iter().skip(1).enumerate() {
            assert!(*s > 0, "All dimension must > 0. Dimension {} == {}", i, s);
            size *= s;
        }
        assert!(size > 0, "Number of dimensions must be greater than 0");

        Self {
            storage: B::DeviceTensor::zeros(size),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(shape),
            shape: *shape,
        }
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType + One,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorOne<T>,
{
    pub fn ones(shape: &[usize; D]) -> Self {
        let mut size = shape[0];
        for (i, s) in shape.iter().skip(1).enumerate() {
            assert!(*s > 0, "All dimension must > 0. Dimension {} == {}", i, s);
            size *= s;
        }
        assert!(size > 0, "Number of dimensions must be greater than 0");
        Self {
            storage: B::DeviceTensor::ones(size),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(shape),
            shape: *shape,
        }
    }
}

impl<const D: usize, T, B> Tensor<D, T, B>
where
    T: DataType,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensor<T>,
{
    pub fn with_data(
        shape: &[usize; D],
        strides: &[usize; D],
        offset: usize,
        data: Arc<[T]>,
    ) -> Self {
        Self {
            storage: B::DeviceTensor::with_data(data),
            device: B::Device::default(),
            offset,
            strides: *strides,
            shape: *shape,
        }
    }

    pub fn filled(shape: &[usize; D], value: T) -> Self {
        let mut size = shape[0];
        for (i, s) in shape.iter().skip(1).enumerate() {
            assert!(*s > 0, "All dimension must > 0. Dimension {} == {}", i, s);
            size *= s;
        }
        assert!(size > 0, "Number of dimensions must be greater than 0");

        Self {
            storage: B::DeviceTensor::filled(size, value),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(shape),
            shape: *shape,
        }
    }

    pub fn random<G>(shape: &[usize; D], random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        let mut size = shape[0];
        for (i, s) in shape.iter().skip(1).enumerate() {
            assert!(*s > 0, "All dimension must > 0. Dimension {} == {}", i, s);
            size *= s;
        }
        assert!(size > 0, "Number of dimensions must be greater than 0");

        Self {
            storage: B::DeviceTensor::random(size, random_generator),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(shape),
            shape: *shape,
        }
    }
}

impl<T, B> Tensor<1, T, B>
where
    T: DataType + Default,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorDefault<T>,
{
    pub fn vector_default(size: usize) -> Self {
        assert!(size > 0, "Size must be greater than 0");
        Self {
            storage: B::DeviceTensor::default(size),
            device: B::Device::default(),
            offset: 0,
            strides: [1],
            shape: [size],
        }
    }
}

impl<T, B> Tensor<1, T, B>
where
    T: DataType + Zero,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorZero<T>,
{
    pub fn vector_zeros(size: usize) -> Self {
        assert!(size > 0, "Size must be greater than 0");
        Self {
            storage: B::DeviceTensor::zeros(size),
            device: B::Device::default(),
            offset: 0,
            strides: [1],
            shape: [size],
        }
    }
}

impl<T, B> Tensor<1, T, B>
where
    T: DataType + One,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorOne<T>,
{
    pub fn vector_ones(size: usize) -> Self {
        assert!(size > 0, "Size must be greater than 0");
        Self {
            storage: B::DeviceTensor::ones(size),
            device: B::Device::default(),
            offset: 0,
            strides: [1],
            shape: [size],
        }
    }
}

impl<T, B> Tensor<1, T, B>
where
    T: DataType,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensor<T>,
{
    pub fn vector_with_data(size: usize, stride: usize, offset: usize, data: Arc<[T]>) -> Self {
        assert!(size > 0, "Size must be greater than 0");
        Self {
            storage: B::DeviceTensor::with_data(data),
            device: B::Device::default(),
            offset,
            strides: [stride],
            shape: [size],
        }
    }

    pub fn vector_filled(size: usize, value: T) -> Self {
        assert!(size > 0, "Size must be greater than 0");
        Self {
            storage: B::DeviceTensor::filled(size, value),
            device: B::Device::default(),
            offset: 0,
            strides: [1],
            shape: [size],
        }
    }

    pub fn vector_random<G>(size: usize, random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        assert!(size > 0, "Size must be greater than 0");
        Self {
            storage: B::DeviceTensor::random(size, random_generator),
            device: B::Device::default(),
            offset: 0,
            strides: [1],
            shape: [size],
        }
    }
}

impl<T, B> Tensor<2, T, B>
where
    T: DataType + One + Zero,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorIdentity<T>,
{
    pub fn identity(size: usize) -> Self {
        assert!(size > 0, "Size must be greater than 0");
        let shape = [size, size];
        Self {
            storage: B::DeviceTensor::identity(size),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(&shape),
            shape,
        }
    }
}

impl<T, B> Tensor<2, T, B>
where
    T: DataType + Zero,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorZero<T>,
{
    pub fn matrix_zeros(rows: usize, cols: usize) -> Self {
        assert!(rows > 0, "Rows must be greater than 0");
        assert!(cols > 0, "Cols must be greater than 0");
        let shape = [rows, cols];
        Self {
            storage: B::DeviceTensor::zeros(rows * cols),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(&shape),
            shape,
        }
    }
}

impl<T, B> Tensor<2, T, B>
where
    T: DataType + Default,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorDefault<T>,
{
    pub fn matrix_default(rows: usize, cols: usize) -> Self {
        assert!(rows > 0, "Rows must be greater than 0");
        assert!(cols > 0, "Cols must be greater than 0");
        let shape = [rows, cols];
        Self {
            storage: B::DeviceTensor::default(rows * cols),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(&shape),
            shape,
        }
    }
}

impl<T, B> Tensor<2, T, B>
where
    T: DataType + One,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensorOne<T>,
{
    pub fn matrix_ones(rows: usize, cols: usize) -> Self {
        assert!(rows > 0, "Rows must be greater than 0");
        assert!(cols > 0, "Cols must be greater than 0");
        let shape = [rows, cols];
        Self {
            storage: B::DeviceTensor::ones(rows * cols),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(&shape),
            shape,
        }
    }
}

impl<T, B> Tensor<2, T, B>
where
    T: DataType,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensor<T>,
{
    pub fn matrix_with_data(
        rows: usize,
        cols: usize,
        strides: &[usize; 2],
        offset: usize,
        data: Arc<[T]>,
    ) -> Self {
        assert!(rows > 0, "Rows must be greater than 0");
        assert!(cols > 0, "Cols must be greater than 0");
        let shape = [rows, cols];
        Self {
            storage: B::DeviceTensor::with_data(data),
            device: B::Device::default(),
            offset,
            strides: *strides,
            shape,
        }
    }

    pub fn matrix_filled(rows: usize, cols: usize, value: T) -> Self {
        assert!(rows > 0, "Rows must be greater than 0");
        assert!(cols > 0, "Cols must be greater than 0");
        let shape = [rows, cols];
        Self {
            storage: B::DeviceTensor::filled(rows * cols, value),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(&shape),
            shape,
        }
    }

    pub fn matrix_random<G>(rows: usize, cols: usize, random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        assert!(rows > 0, "Rows must be greater than 0");
        assert!(cols > 0, "Cols must be greater than 0");
        let shape = [rows, cols];
        Self {
            storage: B::DeviceTensor::random(rows * cols, random_generator),
            device: B::Device::default(),
            offset: 0,
            strides: Self::get_strides(&shape),
            shape,
        }
    }
}

impl<const D: usize, T, B> ops::Index<&[usize; D]> for Tensor<D, T, B>
where
    T: DataType,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensor<T>,
{
    type Output = T;

    fn index(&self, index: &[usize; D]) -> &Self::Output {
        assert!(
            index.iter().zip(self.shape).all(|(&i, dim)| i < dim),
            "index out of bounds index: {:?}, shape: {:?}",
            index,
            self.shape
        );
        let flat_index = index
            .iter()
            .zip(self.strides)
            .fold(self.offset, |acc, (i, dim)| acc + i * dim);

        self.storage.index(flat_index)
    }
}

impl<T, B> ops::Index<usize> for Tensor<1, T, B>
where
    T: DataType,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensor<T>,
{
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        assert!(
            index < self.shape[0],
            "index out of bounds index: {}, shape: {}",
            index,
            self.shape[0]
        );
        let flat_index = self.offset + index * self.strides[0];
        self.storage.index(flat_index)
    }
}

impl<T, B> ops::Index<(usize, usize)> for Tensor<2, T, B>
where
    T: DataType,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensor<T>,
{
    type Output = T;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        assert!(
            index.0 < self.shape[0],
            "index out of bounds index: {:?}, shape: {:?}",
            index,
            self.shape
        );
        assert!(
            index.1 < self.shape[1],
            "index out of bounds index: {:?}, shape: {:?}",
            index,
            self.shape
        );

        let flat_index = self.offset + index.0 * self.strides[0] + index.1 * self.strides[1];
        self.storage.index(flat_index)
    }
}

impl<T, B> ops::Index<(usize, usize, usize)> for Tensor<3, T, B>
where
    T: DataType,
    B: Backend,
    B::DeviceTensor<T>: DeviceTensor<T>,
{
    type Output = T;

    fn index(&self, index: (usize, usize, usize)) -> &Self::Output {
        assert!(
            index.0 < self.shape[0],
            "index out of bounds index: {:?}, shape: {:?}",
            index,
            self.shape
        );
        assert!(
            index.1 < self.shape[1],
            "index out of bounds index: {:?}, shape: {:?}",
            index,
            self.shape
        );
        assert!(
            index.2 < self.shape[2],
            "index out of bounds index: {:?}, shape: {:?}",
            index,
            self.shape
        );
        let flat_index = self.offset
            + index.0 * self.strides[0]
            + index.1 * self.strides[1]
            + index.2 * self.strides[2];
        self.storage.index(flat_index)
    }
}

#[cfg(test)]
mod tensor_tests {
    use crate::backend::{cpu::CPU, temp_tensor::Tensor};

    #[test]
    fn new_zeros() {
        let shape = [1, 2, 3];
        let strides = [6, 3, 1];
        let expected_value = 0f32;

        let a = Tensor::<3, f32, CPU>::zeros(&shape);

        assert!(
            a.shape() == &shape,
            "Wrong shape. Expected: {:?} got {:?}",
            &shape,
            a.shape()
        );

        assert!(
            a.strides() == &strides,
            "Wrong strides. Expected: {:?}, got {:?}",
            &strides,
            a.strides()
        );

        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let value = a[(i, j, k)];
                    assert!(
                        value == expected_value,
                        "Matrix at {}x{} must be {} got {}",
                        i,
                        j,
                        expected_value,
                        value
                    );
                }
            }
        }
    }

    #[test]
    fn new_filled() {
        let shape = [1, 2, 3];
        let strides = [6, 3, 1];
        let expected_value = 99f32;

        let a = Tensor::<3, f32, CPU>::filled(&shape, expected_value);

        assert!(
            a.shape() == &shape,
            "Wrong shape. Expected: {:?} got {:?}",
            &shape,
            a.shape()
        );

        assert!(
            a.strides() == &strides,
            "Wrong strides true: {:?}, got {:?}",
            &strides,
            a.strides()
        );

        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let value = a[(i, j, k)];
                    assert!(
                        value == expected_value,
                        "Matrix at {}x{} must be {} got {}",
                        i,
                        j,
                        expected_value,
                        value
                    );
                }
            }
        }
    }

    #[test]
    fn new_identity() {
        let size = 3;
        let strides = [3, 1];
        let shape = [3, 3];

        let a = Tensor::<2, f32, CPU>::identity(size);

        assert!(
            a.shape() == &shape,
            "Wrong shape. Expected: {:?} got {:?}",
            &shape,
            a.shape()
        );
        assert!(
            a.strides == strides,
            "Wrong strides true: {:?}, got {:?}",
            strides,
            a.strides
        );

        for i in 0..size {
            for j in 0..size {
                let value = a[(i, j)];
                let expected_value = if i == j { 1f32 } else { 0f32 };
                assert!(
                    value == expected_value,
                    "Identity matrix at {}x{} must be {} got {}",
                    i,
                    j,
                    expected_value,
                    value
                );
            }
        }
    }

    #[test]
    fn new_with_data() {
        let shape = [2, 2, 2];
        let strides = [4, 2, 1];
        let data = (0..8).map(|x| x as f32).collect();

        let a = Tensor::<3, f32, CPU>::with_data(&shape, &strides, 0, data);

        assert!(
            a.shape() == &shape,
            "Wrong shape. Expected: {:?} got {:?}",
            &shape,
            a.shape()
        );
        let mut expected_value = 0f32;
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let value = a[(i, j, k)];
                    assert!(
                        value == expected_value,
                        "Matrix at {}x{} must be {} got {}",
                        i,
                        j,
                        expected_value,
                        value
                    );
                    expected_value += 1f32;
                }
            }
        }
    }

    #[test]
    fn new_vec() {
        let size = 3;
        let strides = [1];
        let expected_value = 99f32;

        let a = Tensor::<1, f32, CPU>::vector_filled(3, expected_value);

        assert!(
            a.shape() == &[size],
            "Wrong shape. Expected: {:?} got {:?}",
            &[size],
            a.shape()
        );

        assert!(
            a.strides() == &strides,
            "Wrong strides true: {:?}, got {:?}",
            &strides,
            a.strides()
        );

        for i in 0..size {
            let value = a[i];
            assert!(
                value == expected_value,
                "Vector at {} must be {} got {}",
                i,
                expected_value,
                value
            );
        }
    }
}
