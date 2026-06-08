"""
Mission 15 - Researcher 1: Data Preprocessing, Modeling, and Model Serialization
데이터 전처리, 모델 학습, 모델 저장을 자동화하는 스크립트
"""

import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings('ignore')


def load_data(train_path, test_path):
    """데이터 로드"""
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    return df_train, df_test


def preprocess_data(df_train, df_test):
    """데이터 전처리: 범주형 변수 인코딩"""
    df_train_processed = df_train.copy()
    df_test_processed = df_test.copy()
    
    if 'Extracurricular Activities' in df_train_processed.columns:
        df_train_processed['Extracurricular Activities'] = (
            df_train_processed['Extracurricular Activities'] == 'Yes'
        ).astype(int)
        df_test_processed['Extracurricular Activities'] = (
            df_test_processed['Extracurricular Activities'] == 'Yes'
        ).astype(int)
    
    return df_train_processed, df_test_processed


def prepare_features_labels(df_train, df_test):
    """특성과 타겟 분리"""
    X_train = df_train.drop('Performance Index', axis=1)
    y_train = df_train['Performance Index']
    
    if 'Performance Index' in df_test.columns:
        X_test = df_test.drop('Performance Index', axis=1)
        y_test = df_test['Performance Index']
        has_test_labels = True
    else:
        X_test = df_test.copy()
        y_test = None
        has_test_labels = False
    
    return X_train, y_train, X_test, y_test, has_test_labels


def scale_features(X_train, X_test):
    """특성 정규화"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def train_models(X_train_scaled, y_train, X_test_scaled, y_test, has_test_labels):
    """여러 모델 학습 및 평가"""
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for model_name, model in models.items():
        model.fit(X_train_scaled, y_train)
        
        y_pred_train = model.predict(X_train_scaled)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        train_r2 = r2_score(y_train, y_pred_train)
        
        results[model_name] = {
            'model': model,
            'train_rmse': train_rmse,
            'train_r2': train_r2
        }
        
        if has_test_labels:
            y_pred_test = model.predict(X_test_scaled)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_r2 = r2_score(y_test, y_pred_test)
            results[model_name]['test_rmse'] = test_rmse
            results[model_name]['test_r2'] = test_r2
    
    return results


def select_best_model(results, has_test_labels):
    """최적 모델 선택"""
    if has_test_labels:
        best_model_name = min(results, key=lambda x: results[x]['test_rmse'])
    else:
        best_model_name = min(results, key=lambda x: results[x]['train_rmse'])
    
    return best_model_name


def save_model(best_model, scaler, feature_names, best_model_name, output_path='model.pkl'):
    """모델 저장"""
    model_artifacts = {
        'model': best_model,
        'scaler': scaler,
        'feature_names': feature_names,
        'model_name': best_model_name
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(model_artifacts, f)
    
    return output_path


def print_summary(df_train, df_test, X_train, results, best_model_name):
    """최종 요약 출력"""
    print("\n" + "="*70)
    print("Mission 15 - 연구자 1 최종 분석 보고서")
    print("="*70)
    
    print(f"\n데이터셋 요약:")
    print(f"   - 훈련 샘플 수: {len(df_train):,}")
    print(f"   - 테스트 샘플 수: {len(df_test):,}")
    print(f"   - 특성 개수: {len(X_train.columns)}")
    print(f"   - 특성명: {', '.join(X_train.columns)}")
    
    print(f"\n학습된 모델:")
    for model_name, result in results.items():
        if 'test_rmse' in result:
            print(f"   - {model_name}")
            print(f"     └─ 훈련 RMSE: {result['train_rmse']:.4f}, 테스트 RMSE: {result['test_rmse']:.4f}")
        else:
            print(f"   - {model_name}")
            print(f"     └─ 훈련 RMSE: {result['train_rmse']:.4f}")
    
    print(f"\n최적 모델: {best_model_name}")
    print(f"   - 훈련 RMSE: {results[best_model_name]['train_rmse']:.4f}")
    if 'test_rmse' in results[best_model_name]:
        print(f"   - 테스트 RMSE: {results[best_model_name]['test_rmse']:.4f}")
        print(f"   - 테스트 R²: {results[best_model_name]['test_r2']:.4f}")
    else:
        print(f"   - 훈련 R²: {results[best_model_name]['train_r2']:.4f}")
    
    print(f"\n생성된 결과 파일:")
    print(f"   model.pkl (연구자 2용)")
    
    print("\n" + "="*70)
    print("분석 완료. 모델이 저장되었습니다.")
    print("="*70)


def main():
    """메인 실행 함수"""
    print("Mission 15 - 연구자 1 자동화 파이프라인 시작")
    print("-" * 70)
    
    train_path = './dataset/mission15_train.csv'
    test_path = './dataset/mission15_test.csv'
    
    print("1단계: 데이터 로드 중...")
    df_train, df_test = load_data(train_path, test_path)
    print(f"   완료. 훈련: {df_train.shape}, 테스트: {df_test.shape}")
    
    print("2단계: 데이터 전처리 중...")
    df_train_processed, df_test_processed = preprocess_data(df_train, df_test)
    print("   완료.")
    
    print("3단계: 특성과 타겟 분리 중...")
    X_train, y_train, X_test, y_test, has_test_labels = prepare_features_labels(
        df_train_processed, df_test_processed
    )
    print(f"   완료. X_train: {X_train.shape}, y_train: {y_train.shape}")
    
    print("4단계: 특성 정규화 중...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    print("   완료.")
    
    print("5단계: 모델 학습 중...")
    results = train_models(X_train_scaled, y_train, X_test_scaled, y_test, has_test_labels)
    print("   완료. 3개 모델 학습됨.")
    
    print("6단계: 최적 모델 선택 중...")
    best_model_name = select_best_model(results, has_test_labels)
    best_model = results[best_model_name]['model']
    print(f"   완료. 최적 모델: {best_model_name}")
    
    print("7단계: 모델 저장 중...")
    output_path = save_model(best_model, scaler, list(X_train.columns), best_model_name)
    print(f"   완료. 저장 위치: {output_path}")
    
    print_summary(df_train, df_test, X_train, results, best_model_name)


if __name__ == '__main__':
    main()
