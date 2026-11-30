#include <potential_evaluator.h>

#include <cmath>
#include <limits>

#include <libint2/boys.h>

namespace libheric
{
    static const libint2::FmEval_Chebyshev7<double>& boys_eval()
    {
        static const libint2::FmEval_Chebyshev7<double> eval(4 * MAX_AM);
        return eval;
    }

    potential_evaluator::potential_evaluator(double omega, double cutoff_radius,
                                             double scale_coulomb, double scale_longrange,
                                             double scale_gaussian)
        : total_am(0),
          omega(omega),
          omega2(omega * omega),
          cutoff_radius(cutoff_radius),
          scale_coulomb(scale_coulomb),
          scale_longrange(scale_longrange),
          scale_gaussian(scale_gaussian)
    {
    }

    potential_evaluator::~potential_evaluator() {}

    void potential_evaluator::set_quartet_class(int la, int lb, int lc, int ld)
    {
        this->total_am = la + lb + lc + ld;
    }

    void coulomb_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double T = rho * PQ2;
        boys_eval().eval(G, T, total_am);
        const double scale = prefactor * two_pi * (1.0 / rho);
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
            G[am_idx] *= scale;
    }

    void short_range_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double theta = omega / std::sqrt(rho + omega2);
        const double theta2 = theta * theta;
        const double T = rho * PQ2;
        const double scale_coul = prefactor * two_pi * (1.0 / rho);
        boys_eval().eval(G, T, total_am);
        boys_eval().eval(F_theta, theta2 * T, total_am);
        double scale = theta;
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
        {
            G[am_idx] -= scale * F_theta[am_idx];
            G[am_idx] *= scale_coul;
            scale *= theta2;
        }
    }

    void long_range_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double theta = omega / std::sqrt(rho + omega2);
        const double theta2 = theta * theta;
        const double T = rho * PQ2;
        const double scale_coul = prefactor * two_pi * (1.0 / rho);
        boys_eval().eval(F_theta, theta2 * T, total_am);
        double scale = theta;
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
        {
            G[am_idx] = scale * F_theta[am_idx] * scale_coul;
            scale *= theta2;
        }
    }

    void mix_cl_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double theta = omega / std::sqrt(rho + omega2);
        const double theta2 = theta * theta;
        const double T = rho * PQ2;
        const double scale_coul = prefactor * two_pi * (1.0 / rho);
        boys_eval().eval(G, T, total_am);
        boys_eval().eval(F_theta, theta2 * T, total_am);
        double scale = theta;
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
        {
            G[am_idx] = (G[am_idx]*scale_coulomb + scale * F_theta[am_idx]*scale_longrange) * scale_coul;
            scale *= theta2;
        }
    }

    void gaussian_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double T = rho * PQ2;
        const double alpha = omega2;
        const double scaled_T = -alpha * T / (rho + alpha);
        const double weight = alpha / (rho + alpha);
        const double norm = std::pow(std::numbers::pi / (rho + alpha), 1.5);
        const double e = std::exp(scaled_T);
        const double scale = prefactor * norm;
        double w = 1.0;
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
        {
            G[am_idx] = e * w * scale;
            w *= weight;
        }
    }

    void mix_lg_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double theta = omega / std::sqrt(rho + omega2);
        const double theta2 = theta * theta;
        const double T = rho * PQ2;
        const double alpha = omega2;
        const double scaled_T = -alpha * T / (rho + alpha);
        const double weight = alpha / (rho + alpha);
        const double gnorm = std::pow(std::numbers::pi / (rho + alpha), 1.5);
        const double e = std::exp(scaled_T);
        boys_eval().eval(F_theta, theta2 * T, total_am);
        double scale = theta;
        double w = 1.0;
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
        {
            F_gauss[am_idx] = e * w;
            w *= weight;
            G[am_idx] = prefactor * (F_gauss[am_idx] * gnorm * scale_gaussian +
                                     scale * F_theta[am_idx] * two_pi * (1.0 / rho) * scale_longrange);
            scale *= theta2;
        }
    }

    truncated_evaluator::truncated_evaluator(double omega, double cutoff_radius, double scale_coulomb,
                                             double scale_longrange, double scale_gaussian)
        : potential_evaluator(omega, cutoff_radius, scale_coulomb, scale_longrange, scale_gaussian),
          tc_eval(4 * MAX_AM, std::numeric_limits<double>::epsilon()),
          scratch(4 * MAX_AM)
    {
    }

    void truncated_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double T = rho * PQ2;
        tc_eval.eval(G, rho, T, total_am, cutoff_radius, scratch);
        const double scale = prefactor * two_pi * (1.0 / rho);
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
            G[am_idx] *= scale;
    }

    mix_cl_trunc_evaluator::mix_cl_trunc_evaluator(double omega, double cutoff_radius, double scale_coulomb,
                                                   double scale_longrange, double scale_gaussian)
        : potential_evaluator(omega, cutoff_radius, scale_coulomb, scale_longrange, scale_gaussian),
          tc_eval(4 * MAX_AM, std::numeric_limits<double>::epsilon()),
          scratch(4 * MAX_AM)
    {
    }

    void mix_cl_trunc_evaluator::evaluate(double* G, double rho, double PQ2, double prefactor)
    {
        const double theta = omega / std::sqrt(rho + omega2);
        const double theta2 = theta * theta;
        const double T = rho * PQ2;
        const double scale_coul = prefactor * two_pi * (1.0 / rho);
        tc_eval.eval(G, rho, T, total_am, cutoff_radius, scratch);
        boys_eval().eval(F_coul, T, total_am);
        boys_eval().eval(F_theta, theta2 * T, total_am);
        double scale = theta;
        for(int am_idx = 0;am_idx <= total_am;am_idx++)
        {
            G[am_idx] = (G[am_idx] * (scale_coulomb + scale_longrange) - F_coul[am_idx] * scale_longrange +
                         scale * F_theta[am_idx] * scale_longrange) * scale_coul;
            scale *= theta2;
        }
    }

    std::unique_ptr<potential_evaluator> make_potential_evaluator(potential_operator op, double omega,
                                                                  double cutoff_radius,
                                                                  double scale_coulomb,
                                                                  double scale_longrange,
                                                                  double scale_gaussian)
    {
        switch(op)
        {
            case potential_operator::coulomb:
                return std::make_unique<coulomb_evaluator>(omega, cutoff_radius, scale_coulomb, scale_longrange,
                                                           scale_gaussian);
            case potential_operator::short_range:
                return std::make_unique<short_range_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                               scale_longrange, scale_gaussian);
            case potential_operator::long_range:
                return std::make_unique<long_range_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                              scale_longrange, scale_gaussian);
            case potential_operator::mix_cl:
                return std::make_unique<mix_cl_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                          scale_longrange, scale_gaussian);
            case potential_operator::gaussian:
                return std::make_unique<gaussian_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                            scale_longrange, scale_gaussian);
            case potential_operator::mix_lg:
                return std::make_unique<mix_lg_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                          scale_longrange, scale_gaussian);
            case potential_operator::truncated:
                return std::make_unique<truncated_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                             scale_longrange, scale_gaussian);
            case potential_operator::mix_cl_trunc:
                return std::make_unique<mix_cl_trunc_evaluator>(omega, cutoff_radius, scale_coulomb,
                                                                scale_longrange, scale_gaussian);
            default:
                return nullptr;
        }
    }
}
