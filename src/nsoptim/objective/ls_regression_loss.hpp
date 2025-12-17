//
//  ls_regression_loss.hpp
//  nsoptim
//
//  Created by David Kepplinger on 2018-11-30.
//  Copyright © 2018 David Kepplinger. All rights reserved.
//

#ifndef NSOPTIM_OBJECTIVE_LS_REGRESSION_LOSS_HPP_
#define NSOPTIM_OBJECTIVE_LS_REGRESSION_LOSS_HPP_

#include <algorithm>

#include "../armadillo.hpp"
#include "../objective/convex.hpp"
#include "../container/data.hpp"
#include "../container/regression_coefficients.hpp"
#include "../objective/loss.hpp"

namespace nsoptim {
namespace ls_regression_loss {

//! Compute the minimum of the 1- and infinity norm of the weighted matrix :math:`W X`, where :math:`W` is a diagonal
//! matrix with entries `sqrt_weights`.
inline double TwoNormUpper(const arma::mat& x, const arma::vec& sqrt_weights) {
  double norm_1 = 0, norm_inf = 0;

  // Compute the inf-norm of the weighted matrix
  for (arma::uword i = 0; i < x.n_rows; ++i) {
    const double tmp = sqrt_weights[i] * arma::norm(x.row(i), 1);
    if (tmp > norm_inf) {
      norm_inf = tmp;
    }
  }

  // Compute the 1-norm of the weighted matrix
  for (arma::uword j = 0; j < x.n_cols; ++j) {
    const double tmp = arma::norm(sqrt_weights % x.col(j), 1);
    if (tmp > norm_1) {
      norm_1 = tmp;
    }
  }
  if (norm_1 < norm_inf) {
    return norm_1;
  }
  return norm_inf;
}

}  // namespace ls_regression_loss

//! A regression loss function implementing the un-weighted least-squares loss defined as
//!  1/(2n) * sum_{i = 1}^n (y_i - \hat{\mu} - x_i' . \beta)^2
class LsRegressionLoss : public LossFunction<PredictorResponseData>, public ConvexFunction<LsRegressionLoss> {
 public:
  template<typename>
  using GradientType = RegressionCoefficients<arma::vec>;

  //! Tag this loss function as an LS-type loss.
  struct is_ls_regression_loss_tag {};

  explicit LsRegressionLoss(std::shared_ptr<const PredictorResponseData> data, const bool include_intercept = true)
      : include_intercept_(include_intercept), data_(data), pred_norm_(-1) {}

  LsRegressionLoss(const LsRegressionLoss& other) = default;
  LsRegressionLoss(LsRegressionLoss&& other) = default;
  LsRegressionLoss& operator=(const LsRegressionLoss& other) = default;
  LsRegressionLoss& operator=(LsRegressionLoss&& other) = default;
  ~LsRegressionLoss() = default;

  //! Get the zero coefficients for this loss type.
  //!
  //! @return zero coefficients.
  template<typename T, typename = typename std::enable_if<
    std::is_same<T, RegressionCoefficients<typename T::SlopeCoefficient>>::value, void>::type>
  T ZeroCoefficients() const noexcept {
    return RegressionCoefficients<typename T::SlopeCoefficient>(data_->n_pred());
  }

  //! Evaluate the LS loss function.
  //!
  //! @param where point where to evaluate the loss function.
  //! @return loss evaluated at `where`.
  template<typename T>
  double operator()(const RegressionCoefficients<T>& where) const {
    return Evaluate(where);
  }

  //! Evaluate the LS loss function.
  //!
  //! @param where point where to evaluate the loss function.
  //! @return loss evaluated at `where`.
  template<typename T>
  double Evaluate(const RegressionCoefficients<T>& where) const {
    const arma::vec residuals = data_->cy() - data_->cx() * where.beta;
    if (include_intercept_) {
      return 0.5 * arma::mean(arma::square(residuals - where.intercept));
    }
    return 0.5 * arma::mean(arma::square(residuals));
  }

  //! Get the difference between two sets of regression coefficients.
  //!
  //! For the LS loss, the relative difference is an approximation to the 2-norm of the matrix-vector product
  //! ||X . (beta1 - beta2) + ( mu1 - mu2 )||_2 < |mu1 - mu2| sqrt(n) + ||X|| ||beta1 - beta2||_2
  //!
  //! @param x a set of regression coefficients.
  //! @param y the other set of regression coefficients.
  //! @return the relative difference between `x` and `y`.
  template<typename T>
  double Difference(const RegressionCoefficients<T>& x, const RegressionCoefficients<T>& y) const {
    const double pred_norm = (pred_norm_ < 0) ? std::min(arma::norm(data_->cx(), "inf"), arma::norm(data_->cx(), 1)) :
                                                pred_norm_;
    return std::sqrt(data_->n_obs()) * std::abs(x.intercept - y.intercept) +
      pred_norm * arma::norm(x.beta - y.beta, 2);
  }

  //! Get the difference between two sets of regression coefficients.
  //!
  //! For the LS loss, the relative difference is an approximation to the 2-norm of the matrix-vector product
  //! ||X . (beta1 - beta2) + ( mu1 - mu2 )||_2 < |mu1 - mu2| sqrt(n) + ||X|| ||beta1 - beta2||_2
  //!
  //! @param x a set of regression coefficients.
  //! @param y the other set of regression coefficients.
  //! @return the relative difference between `x` and `y`.
  template<typename T>
  double Difference(const RegressionCoefficients<T>& x, const RegressionCoefficients<T>& y) {
    if (pred_norm_ < 0) {
      pred_norm_ = std::min(arma::norm(data_->cx(), "inf"), arma::norm(data_->cx(), 1));
    }
    return std::sqrt(data_->n_obs()) * std::abs(x.intercept - y.intercept) +
      pred_norm_ * arma::norm(x.beta - y.beta, 2);
  }

  //! Evaluate the gradient of the weighted LS loss at the given coefficient value.
  //!
  //! The gradient of the LS loss is given by
  //! intercept = -1/n * sum_{i = 1}^n w_i (y_i - \hat{\mu} - x_i' . \beta)
  //! beta = -1/n sum_{i = 1}^n w_i (y_i - \hat{\mu} - x_i' . \beta) x_i
  //!
  //! @param coefs the point where the gradient should be evaluated.
  //! @param gradient_intercept a pointer where the gradient of the intercept should be stored at.
  //! @param gradient_beta a pointer where the gradient of the slope should be stored at.
  template<typename T>
  GradientType<T> Gradient(const RegressionCoefficients<T>& where) const {
    const arma::vec neg_residuals = data_->cx() * where.beta - data_->cy();
    if (include_intercept_) {
      return GradientType<T>(arma::mean(neg_residuals) + where.intercept,
                             arma::mean(data_->cx().each_col() % (neg_residuals + where.intercept), 0));
    }
    return GradientType<T>(0, arma::mean(data_->cx().each_col() % neg_residuals, 0));
  }

  //! Access the data used by this weighted LS loss function.
  //!
  //! @return a constant reference to this loss' data.
  const PredictorResponseData& data() const noexcept {
    return *data_;
  }

  //! Check if the intercept term is included in this weighted LS loss function.
  //!
  //! @return `true` if the intercept term is included, `false` otherwise.
  bool IncludeIntercept() const noexcept {
    return include_intercept_;
  }

 private:
  bool include_intercept_;
  std::shared_ptr<const PredictorResponseData> data_;
  double pred_norm_;
};
}  // namespace nsoptim

#endif  // NSOPTIM_OBJECTIVE_LS_REGRESSION_LOSS_HPP_
