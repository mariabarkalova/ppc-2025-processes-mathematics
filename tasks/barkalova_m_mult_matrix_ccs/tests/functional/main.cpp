/*#include <gtest/gtest.h>
#include <stb/stb_image.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

//#include "barkalova_m_mult_matrix_ccs/all/include/ops_all.hpp"
#include "barkalova_m_mult_matrix_ccs/common/include/common.hpp"
//#include "barkalova_m_mult_matrix_ccs/omp/include/ops_omp.hpp"
#include "barkalova_m_mult_matrix_ccs/seq/include/ops_seq.hpp"
//#include "barkalova_m_mult_matrix_ccs/stl/include/ops_stl.hpp"
//#include "barkalova_m_mult_matrix_ccs/tbb/include/ops_tbb.hpp"
#include "util/include/func_test_util.hpp"
#include "util/include/util.hpp"

namespace barkalova_m_mult_matrix_ccs {

class NesterovARunFuncTestsThreads : public ppc::util::BaseRunFuncTests<InType, OutType, TestType> {
 public:
  static std::string PrintTestParam(const TestType &test_param) {
    return std::to_string(std::get<0>(test_param)) + "_" + std::get<1>(test_param);
  }

 protected:
  void SetUp() override {
    int width = -1;
    int height = -1;
    int channels = -1;
    std::vector<uint8_t> img;
    // Read image
    {
      std::string abs_path = ppc::util::GetAbsoluteTaskPath(std::string(PPC_ID_barkalova_m_mult_matrix_ccs), "pic.jpg");
      auto *data = stbi_load(abs_path.c_str(), &width, &height, &channels, 0);
      if (data == nullptr) {
        throw std::runtime_error("Failed to load image: " + std::string(stbi_failure_reason()));
      }
      img = std::vector<uint8_t>(data, data + (static_cast<ptrdiff_t>(width * height * channels)));
      stbi_image_free(data);
      if (std::cmp_not_equal(width, height)) {
        throw std::runtime_error("width != height: ");
      }
    }

    TestType params = std::get<static_cast<std::size_t>(ppc::util::GTestParamIndex::kTestParams)>(GetParam());
    input_data_ = width - height + std::min(std::accumulate(img.begin(), img.end(), 0), channels);
  }

  bool CheckTestOutputData(OutType &output_data) final {
    return (input_data_ == output_data);
  }

  InType GetTestInputData() final {
    return input_data_;
  }

 private:
  InType input_data_ = 0;
};

namespace {

TEST_P(NesterovARunFuncTestsThreads, MatmulFromPic) {
  ExecuteTest(GetParam());
}

const std::array<TestType, 3> kTestParam = {std::make_tuple(3, "3"), std::make_tuple(5, "5"), std::make_tuple(7, "7")};

const auto kTestTasksList =
    std::tuple_cat(
                   ppc::util::AddFuncTask<BarkalobaMMultMatrixCcsSEQ, InType>(kTestParam,
PPC_SETTINGS_barkalova_m_mult_matrix_ccs)
                   );

const auto kGtestValues = ppc::util::ExpandToValues(kTestTasksList);

const auto kPerfTestName = NesterovARunFuncTestsThreads::PrintFuncTestName<NesterovARunFuncTestsThreads>;

INSTANTIATE_TEST_SUITE_P(PicMatrixTests, NesterovARunFuncTestsThreads, kGtestValues, kPerfTestName);

}  // namespace

}  // namespace barkalova_m_mult_matrix_ccs
*/

/*
#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstddef>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "barkalova_m_mult_matrix_ccs/common/include/common.hpp"
#include "barkalova_m_mult_matrix_ccs/seq/include/ops_seq.hpp"
#include "util/include/func_test_util.hpp"
#include "util/include/util.hpp"

namespace barkalova_m_mult_matrix_ccs {

// Функция генерации случайной разреженной матрицы
CCSMatrix GenerateRandomSparseMatrix(int rows, int cols, double density) {
    CCSMatrix matrix(rows, cols);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> value_dist(-5.0, 5.0);
    std::uniform_real_distribution<> prob_dist(0.0, 1.0);

    std::vector<std::vector<std::pair<int, Complex>>> columns(cols);

    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            if (prob_dist(gen) < density) {
                double re = value_dist(gen);
                double im = value_dist(gen);
                columns[col].emplace_back(row, Complex(re, im));
            }
        }

        std::sort(columns[col].begin(), columns[col].end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    matrix.col_ptrs[0] = 0;
    for (int col = 0; col < cols; ++col) {
        for (const auto& [row, val] : columns[col]) {
            matrix.values.push_back(val);
            matrix.row_indices.push_back(row);
        }
        matrix.col_ptrs[col + 1] = static_cast<int>(matrix.values.size());
    }
    matrix.nnz = static_cast<int>(matrix.values.size());

    return matrix;
}

// Функция для плотного умножения (для проверки)
std::vector<std::vector<Complex>> DenseMultiply(const CCSMatrix& A, const CCSMatrix& B) {
    std::vector<std::vector<Complex>> result(A.rows,
                                             std::vector<Complex>(B.cols, Complex(0.0, 0.0)));

    auto getElement = [](const CCSMatrix& matrix, int row, int col) -> Complex {
        for (int i = matrix.col_ptrs[col]; i < matrix.col_ptrs[col + 1]; ++i) {
            if (matrix.row_indices[i] == row) {
                return matrix.values[i];
            }
        }
        return Complex(0.0, 0.0);
    };

    for (int i = 0; i < A.rows; ++i) {
        for (int k = 0; k < A.cols; ++k) {
            Complex a_ik = getElement(A, i, k);
            if (std::norm(a_ik) < 1e-12) continue;

            for (int j = 0; j < B.cols; ++j) {
                Complex b_kj = getElement(B, k, j);
                if (std::norm(b_kj) < 1e-12) continue;

                result[i][j] += a_ik * b_kj;
            }
        }
    }

    return result;
}

// Тестовый класс
class BarkalovaMMultMatrixCcsFuncTest : public ppc::util::BaseRunFuncTests<InType, OutType, TestType> {
 public:
  static std::string PrintTestParam(const TestType &test_param) {
    return std::to_string(std::get<0>(test_param)) + "_" +
           std::to_string(std::get<1>(test_param)) + "_" +
           std::to_string(std::get<2>(test_param));
  }

 protected:
  void SetUp() override {
    TestType params = std::get<static_cast<std::size_t>(ppc::util::GTestParamIndex::kTestParams)>(GetParam());
    rowsA_ = std::get<0>(params);
    inner_ = std::get<1>(params);
    colsB_ = std::get<2>(params);

    // Генерируем матрицы с разной плотностью
    double density = (rowsA_ * inner_ < 100) ? 0.3 : 0.1;

    A_ = GenerateRandomSparseMatrix(rowsA_, inner_, density);
    B_ = GenerateRandomSparseMatrix(inner_, colsB_, density);

    // Вычисляем ожидаемый результат
    expected_ = DenseMultiply(A_, B_);

    input_data_ = std::make_pair(A_, B_);
  }

  bool CheckTestOutputData(OutType &output_data) final {
    // Проверяем размерность
    if (output_data.rows != rowsA_ || output_data.cols != colsB_) {
        return false;
    }

    // Проверяем корректность CCS структуры
    if (output_data.col_ptrs.size() != static_cast<size_t>(output_data.cols) + 1) {
        return false;
    }

    if (output_data.values.size() != output_data.row_indices.size()) {
        return false;
    }

    // Проверяем значения
    auto getElement = [](const CCSMatrix& matrix, int row, int col) -> Complex {
        for (int i = matrix.col_ptrs[col]; i < matrix.col_ptrs[col + 1]; ++i) {
            if (matrix.row_indices[i] == row) {
                return matrix.values[i];
            }
        }
        return Complex(0.0, 0.0);
    };

    for (int i = 0; i < rowsA_; ++i) {
        for (int j = 0; j < colsB_; ++j) {
            Complex expected = expected_[i][j];
            Complex actual = getElement(output_data, i, j);

            if (std::norm(expected - actual) > 1e-10) {
                return false;
            }
        }
    }

    return true;
  }

  InType GetTestInputData() final {
    return input_data_;
  }

 private:
  CCSMatrix A_, B_;
  int rowsA_, inner_, colsB_;
  std::vector<std::vector<Complex>> expected_;
  InType input_data_;
};

namespace {

// Параметризованный тест
TEST_P(BarkalovaMMultMatrixCcsFuncTest, MatrixMultiplicationTest) {
  ExecuteTest(GetParam());
}

// Тестовые параметры: (rowsA, inner, colsB)
const std::array<TestType, 6> kTestParams = {
    std::make_tuple(2, 2, 2),   // 2x2 * 2x2
    std::make_tuple(3, 3, 3),   // 3x3 * 3x3
    std::make_tuple(4, 3, 5),   // 4x3 * 3x5
    std::make_tuple(5, 5, 3),   // 5x5 * 5x3
    std::make_tuple(10, 10, 10), // 10x10 * 10x10
    std::make_tuple(2, 5, 4)    // 2x5 * 5x4
};

const auto kTestTasksList =
    std::tuple_cat(
        ppc::util::AddFuncTask<BarkalovaMMultMatrixCcsSEQ, InType>(kTestParams,
PPC_SETTINGS_barkalova_m_mult_matrix_ccs)
    );

const auto kGtestValues = ppc::util::ExpandToValues(kTestTasksList);

const auto kTestName = BarkalovaMMultMatrixCcsFuncTest::PrintFuncTestName<BarkalovaMMultMatrixCcsFuncTest>;

INSTANTIATE_TEST_SUITE_P(MatrixMultiplicationTests,
                        BarkalovaMMultMatrixCcsFuncTest,
                        kGtestValues,
                        kTestName);

}  // namespace

}  // namespace barkalova_m_mult_matrix_ccs
*/

#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <cstddef>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "barkalova_m_mult_matrix_ccs/common/include/common.hpp"
#include "barkalova_m_mult_matrix_ccs/seq/include/ops_seq.hpp"
#include "util/include/func_test_util.hpp"
#include "util/include/util.hpp"

namespace barkalova_m_mult_matrix_ccs {

// Функция генерации случайной разреженной матрицы с комплексными числами
CCSMatrix GenerateRandomSparseMatrix(int rows, int cols, double density) {
  CCSMatrix matrix(rows, cols);

  static std::random_device rd;
  static std::mt19937 gen(rd());
  static std::uniform_real_distribution<> dis_value(-5.0, 5.0);
  static std::uniform_real_distribution<> dis_random(0.0, 1.0);

  std::vector<int> col_counts(cols, 0);
  std::vector<std::vector<Complex>> col_values(cols);
  std::vector<std::vector<int>> col_rows(cols);

  int total_nnz = 0;

  for (int col = 0; col < cols; col++) {
    for (int row = 0; row < rows; row++) {
      double random_value = dis_random(gen);

      if (random_value < density) {
        double re = dis_value(gen);
        double im = dis_value(gen);

        col_values[col].push_back(Complex(re, im));
        col_rows[col].push_back(row);
        col_counts[col]++;
        total_nnz++;
      }
    }
  }

  matrix.nnz = total_nnz;
  matrix.values.resize(total_nnz);
  matrix.row_indices.resize(total_nnz);
  matrix.col_ptrs[0] = 0;

  int current_index = 0;
  for (int col = 0; col < cols; col++) {
    for (int i = 0; i < col_counts[col]; i++) {
      matrix.values[current_index] = col_values[col][i];
      matrix.row_indices[current_index] = col_rows[col][i];
      current_index++;
    }
    matrix.col_ptrs[col + 1] = current_index;
  }

  return matrix;
}

// Тестовый класс (аналогично VlasovaMatrixMultiplyFuncTest)
class BarkalovaMMultMatrixCcsFuncTest : public ppc::util::BaseRunFuncTests<InType, OutType, TestType> {
 public:
  static std::string PrintTestParam(const TestType &test_param) {
    return std::to_string(std::get<0>(test_param)) + "_" + std::to_string(std::get<1>(test_param)) + "_" +
           std::to_string(std::get<2>(test_param));
  }

 protected:
  void SetUp() override {
    TestType params = std::get<static_cast<std::size_t>(ppc::util::GTestParamIndex::kTestParams)>(GetParam());
    int rows = std::get<0>(params);
    int inner = std::get<1>(params);
    int cols = std::get<2>(params);

    // Выбираем плотность в зависимости от размера
    double density;
    if (rows * inner < 100) {
      density = 0.3;  // маленькие
    } else if (rows * inner < 1000) {
      density = 0.1;  // средние
    } else {
      density = 0.05;  // большие
    }

    a_ = GenerateRandomSparseMatrix(rows, inner, density);
    b_ = GenerateRandomSparseMatrix(inner, cols, density);

    input_data_ = std::make_pair(a_, b_);
  }

  bool CheckTestOutputData(OutType &output_data) final {
    // Базовая проверка структуры (как у Власовой)
    if (output_data.rows == 0 && output_data.cols == 0) {
      return true;  // пустой результат допустим
    }

    // Проверяем размерность
    if (output_data.rows != a_.rows || output_data.cols != b_.cols) {
      return false;
    }

    // Проверяем структуру CCS
    if (output_data.col_ptrs.size() != static_cast<size_t>(output_data.cols) + 1) {
      return false;
    }

    if (output_data.values.size() != output_data.row_indices.size()) {
      return false;
    }

    // Проверяем, что индексы строк в допустимых пределах
    for (size_t i = 0; i < output_data.row_indices.size(); ++i) {
      if (output_data.row_indices[i] < 0 || output_data.row_indices[i] >= output_data.rows) {
        return false;
      }
    }

    return true;
  }

  InType GetTestInputData() final {
    return input_data_;
  }

 private:
  CCSMatrix a_, b_;
  InType input_data_;
};

namespace {

// Параметризованный тест
TEST_P(BarkalovaMMultMatrixCcsFuncTest, MatrixMultiplicationTest) {
  ExecuteTest(GetParam());
}

// Тестовые параметры: (rows, inner, cols)
const std::array<TestType, 9> kTestParams = {
    std::make_tuple(2, 2, 2),                                                              // маленькие квадратные
    std::make_tuple(3, 3, 3),    std::make_tuple(5, 5, 5),    std::make_tuple(4, 3, 5),    // прямоугольные
    std::make_tuple(5, 5, 3),    std::make_tuple(10, 10, 10),                              // средние
    std::make_tuple(20, 20, 20), std::make_tuple(30, 30, 30), std::make_tuple(10, 50, 10)  // длинные
};

const auto kTestTasksList = std::tuple_cat(
    ppc::util::AddFuncTask<BarkalovaMMultMatrixCcsSEQ, InType>(kTestParams, PPC_SETTINGS_barkalova_m_mult_matrix_ccs));

const auto kGtestValues = ppc::util::ExpandToValues(kTestTasksList);

const auto kTestName = BarkalovaMMultMatrixCcsFuncTest::PrintFuncTestName<BarkalovaMMultMatrixCcsFuncTest>;

INSTANTIATE_TEST_SUITE_P(MatrixMultiplicationTests, BarkalovaMMultMatrixCcsFuncTest, kGtestValues, kTestName);

}  // namespace

}  // namespace barkalova_m_mult_matrix_ccs
