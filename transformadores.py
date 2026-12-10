import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class IngenieriaAcademica(BaseEstimator, TransformerMixin):
    """
    Crea variables derivadas de rendimiento relativo, evolución entre semestres
    y riesgo financiero sin depender de estadísticos globales (cero fuga de datos).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()

        # Tasas de aprobación por semestre (evitando división por 0)
        enr_1 = X_out['Curricular units 1st sem (enrolled)']
        app_1 = X_out['Curricular units 1st sem (approved)']
        X_out['tasa_aprobacion_1sem'] = np.where(enr_1 > 0, app_1 / enr_1, 0.0)

        enr_2 = X_out['Curricular units 2nd sem (enrolled)']
        app_2 = X_out['Curricular units 2nd sem (approved)']
        X_out['tasa_aprobacion_2sem'] = np.where(enr_2 > 0, app_2 / enr_2, 0.0)

        # Trayectoria: cambio de rendimiento entre 1.er y 2.do semestre
        X_out['delta_tasa_aprobacion'] = X_out['tasa_aprobacion_2sem'] - X_out['tasa_aprobacion_1sem']
        X_out['delta_nota_semestral'] = (
            X_out['Curricular units 2nd sem (grade)'] - X_out['Curricular units 1st sem (grade)']
        )
        X_out['delta_materias_aprobadas'] = app_2 - app_1

        # Acumulados del primer año completo
        X_out['total_aprobadas_anio'] = app_1 + app_2
        X_out['total_sin_evaluar_anio'] = (
            X_out['Curricular units 1st sem (without evaluations)']
            + X_out['Curricular units 2nd sem (without evaluations)']
        )

        # Indicador compuesto de vulnerabilidad financiera
        X_out['alerta_financiera'] = (
            (X_out['Debtor'] == 1) | (X_out['Tuition fees up to date'] == 0)
        ).astype(int)

        return X_out
