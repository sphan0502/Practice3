"""
================================================================================
[프로그램 개요]
- 프로그램명: [Day 2] 실습 3 - Pandas EDA, Polars Lazy, DuckDB SQL 성능 비교
- 최초 작성일: 2026-07-16
- 주요 기능:
  1. Pandas를 통한 대용량 데이터 기본 EDA 및 IQR 기반 이상치 제거
  2. Pandas Groupby Named Aggregation을 사용한 매출 집계 및 정렬
  3. Polars Lazy API를 사용한 동일 집계 구현 및 최적화
  4. DuckDB SQL을 사용한 동일 집계 및 세 도구의 시간 측정(timeit)을 통한 성능 분석
================================================================================
"""

import timeit
import pandas as pd
import polars as pl
import duckdb

# ==========================================
# [Step 1] Pandas EDA & IQR 이상치 제거
# ==========================================
def run_pandas_eda():
    print("\n" + "="*50)
    print(" [Step 1] Pandas EDA & IQR 이상치 제거 시작")
    print("="*50)
    
    # 데이터 로딩
    df = pd.read_csv("sales_100k.csv")
    
    # 기본 정보 확인
    print("\n--- [1] 데이터 기본 정보 (info) ---")
    df.info()
    
    print("\n--- [2] 컬럼별 결측치 개수 ---")
    print(df.isnull().sum())
    
    # 수치형 데이터인 amount 컬럼의 이상치를 IQR 방법으로 제거
    # 결측치 제거 후 계산 진행
    df_clean_amount = df.dropna(subset=['amount']).copy()
    
    Q1 = df_clean_amount['amount'].quantile(0.25)
    Q3 = df_clean_amount['amount'].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # IQR 정상 범위 데이터만 필터링
    df_filtered = df_clean_amount[df_clean_amount['amount'].between(lower_bound, upper_bound)].copy()
    
    print(f"\n이상치 제거 전 행 수: {len(df):,}개")
    print(f"이상치 제거 후 행 수: {len(df_filtered):,}개")
    print(f"제거된 이상치 및 결측치 수: {len(df) - len(df_filtered):,}개")
    print("="*50)
    
    return df_filtered

# ==========================================
# [Step 2] Pandas Groupby Named Aggregation
# ==========================================
def run_pandas_groupby(df):
    """
    지역(region)과 카테고리(category)별 총매출, 평균, 건수를
    Named Aggregation으로 계산하고 총매출 기준 내림차순 정렬합니다.
    """
    result = df.groupby(['region', 'category'], dropna=True).agg(
        total=('amount', 'sum'),
        mean=('amount', 'mean'),
        count=('amount', 'count')
    ).sort_values(by='total', ascending=False)
    
    return result

# ==========================================
# [Step 3] Polars Lazy API 동일 집계
# ==========================================
def run_polars_lazy():
    """
    Polars Lazy API (scan_csv)를 사용하여 동일한 조건의 필터링 및 집계를 수행합니다.
    """
    # scan_csv로 지연 평가(Lazy) 트리거 생성
    q = (
        pl.scan_csv("sales_100k.csv")
        .drop_nulls(subset=["amount", "region", "category"])
        .group_by(["region", "category"])
        .agg([
            pl.col("amount").sum().alias("total"),
            pl.col("amount").mean().alias("mean"),
            pl.col("amount").count().alias("count")
        ])
        .sort("total", descending=True)
    )
    # collect()로 실제 연산 수행
    return q.collect()

# ==========================================
# [Step 4] DuckDB SQL 동일 집계
# ==========================================
def run_duckdb_sql():
    """
    DuckDB SQL을 사용하여 csv 파일에 직접 쿼리를 수행하고 결과를 반환합니다.
    """
    query = """
        SELECT region, category,
               SUM(amount) AS total,
               AVG(amount) AS mean,
               COUNT(amount) AS count
        FROM 'sales_100k.csv'
        WHERE amount IS NOT NULL
          AND region IS NOT NULL
          AND category IS NOT NULL
        GROUP BY region, category
        ORDER BY total DESC
    """
    return duckdb.sql(query).df()


# ==========================================
# [Step 5] 전체 파이프라인 및 성능 비교 실행
# ==========================================
def main():
    # 1. Pandas EDA 및 데이터 정제 실행
    df_clean = run_pandas_eda()
    
    # 2. Pandas Groupby 연산 결과 확인
    print("\n[Pandas Groupby 결과 상위 5개]")
    print(run_pandas_groupby(df_clean).head())
    
    # 3. Polars Lazy 연산 결과 확인
    print("\n[Polars Lazy 결과 상위 5개]")
    print(run_polars_lazy().head())
    
    # 4. DuckDB SQL 연산 결과 확인
    print("\n[DuckDB SQL 결과 상위 5개]")
    print(run_duckdb_sql().head())
    
    # 5. 세 가지 도구의 실행 시간(성능) 비교 측정
    print("\n" + "="*50)
    print(" [성능 비교] 세 도구의 그룹 집계 실행 시간 측정 (반복 횟수: 3회)")
    print("="*50)
    
    # 공정한 비교를 위해 파일 로딩 단계를 포함하여 동일 횟수(number=3)로 비교합니다.
    pandas_time = timeit.timeit(
        stmt="df = pd.read_csv('sales_100k.csv').dropna(subset=['amount', 'region', 'category']); run_pandas_groupby(df)",
        setup="import pandas as pd; from __main__ import run_pandas_groupby",
        number=3
    )
    
    polars_time = timeit.timeit(
        stmt="run_polars_lazy()",
        setup="from __main__ import run_polars_lazy",
        number=3
    )
    
    duckdb_time = timeit.timeit(
        stmt="run_duckdb_sql()",
        setup="from __main__ import run_duckdb_sql",
        number=3
    )
    
    print(f" - Pandas 총 소요시간  : {pandas_time:.4f}초 (평균: {pandas_time/3:.4f}초)")
    print(f" - Polars Lazy 소요시간: {polars_time:.4f}초 (평균: {polars_time/3:.4f}초)")
    print(f" - DuckDB SQL 소요시간 : {duckdb_time:.4f}초 (평균: {duckdb_time/3:.4f}초)")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()