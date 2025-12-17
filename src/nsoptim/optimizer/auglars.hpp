//
//  auglars.hpp
//  nsoptim
//
//  Created by David Kepplinger on 2019-11-14.
//  Copyright © 2019 David Kepplinger. All rights reserved.
//

#ifndef NSOPTIM_OPTIMIZER_AUGLARS_HPP_
#define NSOPTIM_OPTIMIZER_AUGLARS_HPP_

#include <exception>
#include <forward_list>
#include <algorithm>
#include <limits>

#include "../armadillo.hpp"
#include "../container/regression_coefficients.hpp"
#include "../container/data.hpp"
#include "../objective/ls_regression_loss.hpp"
#include "../optimizer/linear_algebra_utilities.hpp"

namespace nsoptim {

struct Optimum {
  arma::uword nnz;
  double lambda;
  std::unique_ptr< RegressionCoefficients<arma::sp_vec> > interpolated_coefs;
  std::unique_ptr< RegressionCoefficients<arma::sp_vec> > coefs;
};

namespace auglars {
//! Proxy class to get the slope coefficients from the LarsPath.
class BetaProxy {
 public:
  //! Create a proxy to an all-0 slope coefficient.
  //!
  //! @param size number of slope coefficients.
  explicit BetaProxy(const arma::uword size) noexcept : size_(size) {}

  //! Create a proxy to the slope coefficients.
  //!
  //! @param size number of slope coefficients.
  //! @param values values of the slope coefficients. Must have the same number of elements as *indices*.
  //! @param indices the indicies of the slope coefficients in *values*.
  BetaProxy(const arma::uword size, double const * values, const arma::uvec& indices) noexcept
    : size_(size), indices_(indices), values_(new double[indices_.n_elem]) {
    std::copy(values, values + indices_.n_elem, values_.get());
  }

  //! Create a proxy to the slope coefficients.
  //!
  //! @param size number of slope coefficients.
  //! @param values values of the slope coefficients. Must have the same number of elements as *indices*.
  //! @param indices the indicies of the slope coefficients in *values*.
  BetaProxy(const arma::uword size, double const * values, arma::uvec&& indices) noexcept
    : size_(size), indices_(std::move(indices)), values_(new double[indices_.n_elem]) {
    std::copy(values, values + indices_.n_elem, values_.get());
  }

  BetaProxy(const BetaProxy& other) = delete;
  BetaProxy& operator=(const BetaProxy& other) = delete;

  BetaProxy(BetaProxy&& other) = default;
  BetaProxy& operator=(BetaProxy&& other) = default;

  //! Get a dense vector representation of the slope coefficients.
  arma::vec beta(std::false_type) {
    arma::vec beta(size_, arma::fill::zeros);
    double * value_ptr = values_.get();
    for (arma::uword i = 0; i < indices_.n_elem; ++i) {
      beta[indices_[i]] = *value_ptr++;
    }
    return beta;
  }

  //! Get a sparse vector representation of the slope coefficients.
  arma::sp_vec beta(std::true_type) {
    arma::sp_vec beta(size_);
    double * value_ptr = values_.get();
    for (arma::uword i = 0; i < indices_.n_elem; ++i) {
      beta[indices_[i]] = *value_ptr++;
    }
    return beta;
  }

 private:
  arma::uword size_;
  arma::uvec indices_;
  std::unique_ptr<double[]> values_;
};

//! A temporary beta proxy not to be used except as an rvalue.
class TemporaryBetaProxy {
 public:
  TemporaryBetaProxy(const TemporaryBetaProxy&) = delete;
  TemporaryBetaProxy& operator=(const TemporaryBetaProxy&) = delete;

  operator BetaProxy() {
    return BetaProxy(size_, values_, std::move(indices_));
  }

  //! Get a dense vector representation of the slope coefficients.
  arma::vec beta(std::false_type) {
    arma::vec beta(size_, arma::fill::zeros);
    double const * value_ptr = values_;
    for (arma::uword i = 0; i < indices_.n_elem; ++i) {
      beta[indices_[i]] = *value_ptr++;
    }
    return beta;
  }

  //! Get a sparse vector representation of the slope coefficients.
  arma::sp_vec beta(std::true_type) {
    arma::sp_vec beta(size_);
    double const * value_ptr = values_;
    for (arma::uword i = 0; i < indices_.n_elem; ++i) {
      beta[indices_[i]] = *value_ptr++;
    }
    return beta;
  }

 private:
  TemporaryBetaProxy(const arma::uword size, double const * values, const arma::uvec& indices) noexcept
    : size_(size), indices_(indices), values_(values) {}

  TemporaryBetaProxy(TemporaryBetaProxy&&) = default;
  TemporaryBetaProxy& operator=(TemporaryBetaProxy&&) = default;

  arma::uword size_;
  arma::uvec indices_;
  double const * values_;

  friend class LarsPath;
};

//! The LARS regularization path.
class LarsPath {
 public:
  LarsPath(const arma::mat& gram, const arma::vec& cor_y, const arma::uword max_active) noexcept
    : chol_(gram, max_active), cor_y_(cor_y), xty_(cor_y), max_cor_(arma::norm(cor_y_, "inf")),
      cor_signs_(max_active), active_beta_(new double[max_active]), max_active_(max_active),
      remaining_usable_vars_(gram.n_cols), dropped_(false) {
      auto insert_it = inactive_.before_begin();
      for (arma::uword ind = 0; ind < gram.n_cols; ++ind) {
        insert_it = inactive_.insert_after(insert_it, ind);
      }
    }

  LarsPath(const LarsPath&) = delete;

  LarsPath& operator=(const LarsPath&) = delete;

  LarsPath(LarsPath&&) = default;
  LarsPath& operator=(LarsPath&&) = default;

  //! Update the diagonal of the Gram matrix.
  //! No other manipulations are performed, hence, the path is invalid afterwards and needs to be reset with `Reset`.
  //!
  //! @param add_gram_diagonal add this number to each diagonal element of the Gram matrix.
  void UpdateGram(const double add_gram_diagonal) noexcept {
    chol_.UpdateMatrixDiagonal(add_gram_diagonal);
  }

  //! Update the diagonal of the Gram matrix.
  //! No other manipulations are performed, hence, the path is invalid afterwards and needs to be reset with `Reset`.
  //!
  //! @param add_gram_diagonal add this vector to the diagonal of the Gram matrix.
  void UpdateGram(const arma::vec& add_gram_diagonal) {
    chol_.UpdateMatrixDiagonal(add_gram_diagonal);
  }

  //! Reset the lars path to the beginning, i.e., no active variables, but use the same Gram matrix.
  //!
  //! @param cor_y the new correlation between X and y.
  void Reset(const arma::vec& cor_y) noexcept {
    chol_.Reset();
    cor_y_ = cor_y;
    max_cor_ = arma::norm(cor_y_, "inf");
    dropped_ = false;
    inactive_.clear();
    remaining_usable_vars_ = chol_.matrix().n_cols;
    auto insert_it = inactive_.before_begin();
    for (arma::uword ind = 0; ind < remaining_usable_vars_; ++ind) {
      insert_it = inactive_.insert_after(insert_it, ind);
    }
  }

  //! Take next step along the LARS path.
  void Next() {
    // If no predictors were dropped previously, find next predictor(s) to activate
    // Compute step direction
    // Find correlations between direction and active/inactive variables
    // Compute step size
    // Check if any predictors are dropped along the step.
    // if so, only take step up until the predictor(s) are dropped
    if (!dropped_) {
      ActivateNext();
    }

    // Compute the step direction.
    arma::vec step_dir = cor_signs_.head(chol_.active_size());
    chol_.Solve(&step_dir);
    // Correlation of active variable with equiangular vector:
    const double cor_active_equi = 1. / std::sqrt(arma::dot(step_dir, cor_signs_.head(chol_.active_size())));
    step_dir *= cor_active_equi;

    // Compute correlations between the equiangular vector and all other variables
    const arma::vec cor_equi_v = chol_.matrix().cols(chol_.active()) * step_dir;

    // Compute step size in the direction of the equiangular vector.
    double step = FindStepSize(cor_active_equi, cor_equi_v);

    // Check if any predictors need to be dropped before taking the step!
    dropped_ = DropAlong(&step_dir, &step);

    // Compute new coefficients
    arma::vec(active_beta_.get(), chol_.active_size(), false, true) += step * step_dir;
    cor_y_ -= step * cor_equi_v;

    // Find new maximum correlation
    max_cor_ = std::numeric_limits<double>::epsilon();
    for (const arma::uword inactive_pred : inactive_) {
      const double tmp = std::abs(cor_y_[inactive_pred]);
      if (max_cor_ < tmp) {
        max_cor_ = tmp;
      }
    }
  }

  TemporaryBetaProxy CurrentSlope() const noexcept {
    return TemporaryBetaProxy(chol_.matrix().n_cols, active_beta_.get(), chol_.active());
  }

  arma::sp_vec UnpenalizedSlope() const noexcept {
    // Re-estimate the slope for the current active predictors
    const arma::uvec active = chol_.active();
    arma::vec xty_active = xty_.elem(active);
    chol_.Solve(&xty_active);

    arma::sp_vec beta(xty_.n_elem);
    for (arma::uword i = 0; i < active.n_elem; ++i) {
      beta[active[i]] = xty_active[i];
    }
    return beta;
  }

  arma::uword max_active() const noexcept {
    return max_active_;
  }

  arma::uword active_size() const noexcept {
    return chol_.active_size();
  }

  double max_cor() const noexcept {
    return max_cor_;
  }

  //! Get the correlation between the predictor and the response.
  double cor_y(const arma::uword predictor) const noexcept {
    return cor_y_[predictor];
  }

  //! Get the diagonal element of the gram matrix associated with *predictor*.
  double GramDiagonal(const arma::uword predictor) const noexcept {
    return chol_.matrix().at(predictor, predictor);
  }

 private:
  //! Activate the next inactive variable(s) with largest correlation with the response.
  void ActivateNext() {
    auto inactive_it = inactive_.begin();
    auto inactive_drop_it = inactive_.before_begin();

    while (inactive_it != inactive_.end()) {
      const arma::uword inactive_pred = *inactive_it++;
      if (max_cor_ <= std::abs(cor_y_[inactive_pred]) + std::numeric_limits<double>::epsilon()) {
        // This currently inactive predictor has maximum correlation with the response. Add it.
        // First add it to the decomposition.
        const bool not_singular = chol_.Add(inactive_pred);
        if (not_singular) {
          // No singularity. Add the variable to the active set.
          const arma::uword new_active_index = chol_.active_size() - 1;
          cor_signs_[new_active_index] = cor_y_[inactive_pred] < 0 ? -1. : 1.;
          active_beta_[new_active_index] = 0;
        } else {
          // Singularity detected! Drop variable for good.
          --remaining_usable_vars_;
          if (remaining_usable_vars_ < max_active_) {
            --max_active_;
          }
        }
        // Remove element from inactive set. Ensure that `inactive_it` is incremented before erasing it!
        inactive_.erase_after(inactive_drop_it);
      } else {
        ++inactive_drop_it;
      }
    }
  }

  //! Compute step size in the direction of the equiangular vector.
  //!
  //! @param cor_active_equi correlation of the newly active predictor with the equiangular vector
  //! @param cor_with_equi correlations of all predictors with the equiangular vector
  //! @return step size
  double FindStepSize(const double cor_active_equi, const arma::vec& cor_with_equi) {
    double step = max_cor_ / cor_active_equi;

    if (chol_.active_size() == max_active_) {
      return step;
    }

    for (const arma::uword inactive_pred : inactive_) {
      const double inactive_cor_with_y = cor_y_[inactive_pred];
      const double inactive_cor_with_equiv = cor_with_equi[inactive_pred];

      double possible_step = (max_cor_ - inactive_cor_with_y) / (cor_active_equi - inactive_cor_with_equiv);
      if (possible_step > std::numeric_limits<double>::epsilon() && possible_step < step) {
        step = possible_step;
      }
      possible_step = (max_cor_ + inactive_cor_with_y) / (cor_active_equi + inactive_cor_with_equiv);
      if (possible_step > std::numeric_limits<double>::epsilon() && possible_step < step) {
        step = possible_step;
      }
    }
    return step;
  }

  //! Drop predictors along the given direction.
  //!
  //! @param direction direction of the next step for all currently active predictors. On output, it will only have
  //!                  as many elements for the retained predictors (if any are dropped).
  //! @param step the desired step size. On output will be updated with the step size until drops happen.
  //! @return true if variables are dropped and the step size & direciton were adjusted. False otherwise.
  bool DropAlong(arma::vec* direction, double* step) {
    std::forward_list<arma::uword> drops;
    for (arma::uword i = 0; i < chol_.active_size(); ++i) {
      // Find smallest *positive* step size which results in a change of signs and is smaller than *step*.
      const double sign_change_step = -active_beta_[i] / direction->at(i);
      if (sign_change_step > 0 && sign_change_step < *step) {
        if (*step > sign_change_step + std::numeric_limits<double>::epsilon()) {
          // Previous smallest positive step is "much" larger than this step. Reset drops.
          drops.clear();
        }
        *step = sign_change_step;
        drops.push_front(i);
      }
    }

    // Drop variables if necessary. drops is in descending order!
    if (!drops.empty()) {
      arma::uword prev_active_size = chol_.active_size();
      const arma::uvec prev_active = chol_.active();
      chol_.Drop(drops.begin(), drops.end());

      // Add dropped variables back to the inactive set and remove traces from the dropped predictor.
      // This implementation requires that the drops are in descending order! It is efficient only if the number of
      // drops is small (which is usually the case)!
      for (const arma::uword drop_ind : drops) {
        std::copy(&active_beta_[drop_ind + 1], &active_beta_[prev_active_size], &active_beta_[drop_ind]);
        inactive_.push_front(prev_active[drop_ind]);
        direction->shed_row(drop_ind);
        // Don't use `shed_row` on the cor_signs_ vector because we don't want a size change!
        std::copy(cor_signs_.memptr() + drop_ind + 1, cor_signs_.memptr() + prev_active_size,
                  cor_signs_.memptr() + drop_ind);
        --prev_active_size;
      }
      return true;
    }
    return false;
  }

  linalg::Cholesky chol_;
  arma::vec cor_y_;
  arma::vec xty_;
  double max_cor_ = 0;
  arma::vec cor_signs_;
  std::forward_list<arma::uword> inactive_;
  std::unique_ptr<double[]> active_beta_;
  arma::uword max_active_;
  arma::uword remaining_usable_vars_;
  bool dropped_;
};
}  // namespace auglars

//! Compute the EN regression estimate using the LARS algorithm on the augmented response vector and predictor
//! matrix.
class AugmentedLarsOptimizer {
  using LossFunction = LsRegressionLoss;
  using Coefficients = RegressionCoefficients<arma::sp_vec>;
  using CoefsPtr = std::unique_ptr< Coefficients >;
  using LossFunctionPtr = std::unique_ptr<LossFunction>;

 public:
  //! Ininitialize the optimizer using the given (weighted) LS loss function and penalty function.
  //!
  //! @param loss a weighted LS loss function.
  explicit AugmentedLarsOptimizer(const LossFunction& loss) noexcept
    : loss_(new LossFunction(loss)), prev_beta_(loss_->data().n_pred()) {
    auto&& data = loss_->data();
    const arma::uword max_active = std::min(data.n_pred(), data.n_obs() - loss_->IncludeIntercept());

    if (loss_->IncludeIntercept()) {
      mean_x_ = arma::mean(data.cx());
      mean_y_ = arma::mean(data.cy());
      const arma::mat centered_x = data.cx().each_row() - mean_x_;
      path_.reset(new auglars::LarsPath(centered_x.t() * centered_x, centered_x.t() * data.cy(), max_active));
    } else {
      mean_x_.reset();
      mean_y_ = 0;
      path_.reset(new auglars::LarsPath(data.cx().t() * data.cx(), data.cx().t() * data.cy(), max_active));
    }
    prev_max_cor_ = path_->max_cor();
  }

  //! Default copy constructor.
  AugmentedLarsOptimizer(const AugmentedLarsOptimizer& other) = delete;

  //! Default copy assignment.
  //!
  //! The copied optimizer will share the identical loss and penalty functions after construction.
  AugmentedLarsOptimizer& operator=(const AugmentedLarsOptimizer& other) = default;

  //! Default move constructor.
  AugmentedLarsOptimizer(AugmentedLarsOptimizer&& other) = default;

  //! Default move assignment operator.
  AugmentedLarsOptimizer& operator=(AugmentedLarsOptimizer&& other) = default;

  ~AugmentedLarsOptimizer() = default;

  //! Find the minimum of the objective function, using the previous solution (or the 0-vector if no
  //! previous solution exists) as starting point.
  //!
  //! @return information about the optimum.
  Optimum Optimize(const double lambda, const arma::uword nnz) {
    auto&& data = loss_->data();
    const double lambda_lasso = data.n_obs() * lambda;

    if (data.n_pred() == 1) {
      return OptimizeSinglePredictor(lambda, lambda_lasso, nnz);
    }

    // Walk along the LARS path until all predictors are added or the LASSO lambda is passed.
    while (path_->active_size() < path_->max_active() && path_->active_size() < nnz &&
           path_->max_cor() > lambda_lasso) {
      prev_beta_ = path_->CurrentSlope();
      prev_max_cor_ = path_->max_cor();
      path_->Next();
    }

    Optimum optim {path_->active_size(), path_->max_cor(), nullptr, nullptr};

    if (path_->max_cor() <= lambda_lasso) {
      // Stopped because lambda is reached.
      optim.lambda = lambda;
      if (path_->active_size() > 0) {
        // The requested LASSO lambda is somewhere between the previous step and the current.
        // This means the solution is the linear interpolation between the previous and the current slope.
        // If the current coefficients are the LS solution (or as close as it gets),
        // the interpolation is a bit different.
        const double mixing = (path_->active_size() == path_->max_active()) ?
          (lambda_lasso / prev_max_cor_) : ((path_->max_cor() - lambda_lasso) / (path_->max_cor() - prev_max_cor_));

        const auto beta = path_->CurrentSlope().beta(std::true_type {});
        optim.interpolated_coefs.reset(new Coefficients(0, mixing * prev_beta_.beta(std::true_type {}) +
                                                          (1 - mixing) * beta));

        if (loss_->IncludeIntercept()) {
          optim.interpolated_coefs->intercept = mean_y_ - arma::as_scalar(mean_x_ * optim.interpolated_coefs->beta);
        }
      } else {
        optim.interpolated_coefs.reset(new Coefficients(0, arma::sp_vec(data.n_pred())));
        if (loss_->IncludeIntercept()) {
          optim.interpolated_coefs->intercept = mean_y_;
        }
      }
    }

    if (path_->active_size() == nnz) {
      // Stopped because the number of non-zero coefficients is reached.
      optim.coefs.reset(new Coefficients(path_->UnpenalizedSlope()));
      if (loss_->IncludeIntercept()) {
        optim.coefs->intercept = mean_y_ - arma::as_scalar(mean_x_ * optim.coefs->beta);
      }
    } else if (path_->max_active() < nnz) {
      optim.nnz = nnz;
    }
    return optim;
  }

 private:
  //! Special case of only a single predictor with sufficiently large norm.
  //! Compute coefficients of the least squares solution.
  Optimum OptimizeSinglePredictor(const double lambda, const double lambda_lasso, const arma::uword max_nnz) {
    Optimum optim {max_nnz, lambda, CoefsPtr(new Coefficients(mean_y_, arma::sp_vec(1))), nullptr};

    if (lambda_lasso < path_->cor_y(0)) {
      optim.interpolated_coefs->beta[0] = (path_->cor_y(0) - lambda_lasso) / path_->GramDiagonal(0);
      optim.interpolated_coefs->intercept -= mean_x_[0] * optim.interpolated_coefs->beta[0];
    }

    if (max_nnz <= 1) {
      optim.nnz = max_nnz;
      optim.coefs = CoefsPtr(new Coefficients(mean_y_, arma::sp_vec(1)));
    }

    if (max_nnz == 1) {
      optim.coefs->beta[0] = path_->cor_y(0) / path_->GramDiagonal(0);
      optim.coefs->intercept -= mean_x_[0] * optim.coefs->beta[0];
    }

    return optim;
  }

  LossFunctionPtr loss_;
  std::unique_ptr<auglars::LarsPath> path_;
  auglars::BetaProxy prev_beta_;
  double prev_max_cor_;

  arma::rowvec mean_x_;
  double mean_y_;
};

}  // namespace nsoptim

#endif  // NSOPTIM_OPTIMIZER_AUGLARS_HPP_
