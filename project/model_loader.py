"""Loads the saved models and data the CineSpark app serves from.

  recommendations  the hybrid K-Means + ALS export written by
                   `project/hybrid_recommender.py --export <dir>` (see its docstring for the files)
  titles/posters   the cleaned items table written by project/preprocess.py (only items/ is read)
  sentiment        the pipeline saved by ml_model.py

Locations, as environment variables [default]:
  CINESPARK_ROOT     [hdfs:///TermProject]   sentiment model at <root>/models/sentiment_model
  CINESPARK_SERVING  [<root>/serving]        the hybrid export
  CINESPARK_CLEAN    [<root>/clean]          preprocess.py output folder (holding items/)
"""
import json
import os

import streamlit as st
from pyspark.ml import PipelineModel
from pyspark.ml.recommendation import ALSModel
from pyspark.sql import SparkSession, functions as F

ROOT = os.environ.get('CINESPARK_ROOT', 'hdfs:///TermProject').rstrip('/')
SERVING = os.environ.get('CINESPARK_SERVING', ROOT + '/serving').rstrip('/')
CLEAN = os.environ.get('CINESPARK_CLEAN', ROOT + '/clean').rstrip('/')


@st.cache_resource
def get_spark():
    spark = SparkSession.builder.appName('CineSpark inference').getOrCreate()
    spark.conf.set('spark.sql.caseSensitive', 'true')
    spark.conf.set('spark.sql.session.timeZone', 'America/Denver')
    return spark


@st.cache_resource
def get_sentiment():
    get_spark()
    return PipelineModel.load(ROOT + '/models/sentiment_model')


@st.cache_resource
def get_metadata():
    """One row per title from preprocess.py's items table (already de-duplicated, poster chosen)."""
    return (get_spark().read.parquet(CLEAN + '/items')
            .select('movie_id', F.col('movie_title').alias('title'), 'categories',
                    F.col('poster_url').alias('url'), 'average_rating', 'rating_number')
            .cache())


@st.cache_resource
def get_serving():
    """The hybrid export. Per-user tables are sorted by reviewer_id, so one lookup reads little."""
    spark = get_spark()
    read = lambda name: spark.read.parquet(f'{SERVING}/{name}')  # noqa: E731
    return {
        'config': json.loads(spark.read.text(SERVING + '/hybrid_config').first()[0]),
        'als': ALSModel.load(SERVING + '/als_model'),
        'user_clusters': read('user_clusters'),
        'user_stats': read('user_stats'),
        'user_index': read('user_index'),
        'item_index': read('item_index').cache(),
        'cluster_lists': read('cluster_lists').cache(),
        'popular': read('popular_list').cache(),
    }


def _user_row(df, reviewer_id, *cols):
    return df.filter(F.col('reviewer_id') == reviewer_id).select(*cols).first()


def _als_list(s, reviewer_id, n):
    """The user's top-n ALS titles, best first ([] if ALS never saw a liked title from them)."""
    user = s['user_index'].filter(F.col('reviewer_id') == reviewer_id).select('user_idx')
    if not user.take(1):
        return []
    rows = (s['als'].recommendForUserSubset(user, n)
            .select(F.posexplode('recommendations').alias('pos', 'r'))
            .select('pos', F.col('r.item_idx').alias('item_idx'))
            .join(s['item_index'], 'item_idx').orderBy('pos').select('movie_id').collect())
    return [r.movie_id for r in rows]


def _blend(a, c, alpha, rrf_k, depth):
    """Reciprocal-rank fusion, identical to hybrid_recommender.blend():
    score = alpha / (rrf_k + rank in ALS list) + (1 - alpha) / (rrf_k + rank in cluster list)."""
    a, c = a[:depth], c[:depth]
    rank_a = {x: i + 1 for i, x in enumerate(a)}
    rank_c = {x: i + 1 for i, x in enumerate(c)}
    score = lambda x: ((alpha / (rrf_k + rank_a[x]) if x in rank_a else 0.0)       # noqa: E731
                       + ((1 - alpha) / (rrf_k + rank_c[x]) if x in rank_c else 0.0))
    return [x for _, x in sorted(((score(x), x) for x in dict.fromkeys(a + c)), reverse=True)]


def _hybrid(reviewer_id, limit):
    """Hybrid list for a reviewer in the export: (ids, how it was made, cluster), or None if unknown."""
    s = get_serving()
    cfg = s['config']
    stats = _user_row(s['user_stats'], reviewer_id, 'n_pos', 'seen')
    if stats is None:
        return None
    seen = set(stats.seen or [])
    cl = _user_row(s['user_clusters'], reviewer_id, 'cluster')
    cluster = cl.cluster if cl else None
    c = [] if cl is None else [r.movie_id for r in s['cluster_lists'].filter(F.col('cluster') == cluster)
                               .orderBy('rank').select('movie_id').collect() if r.movie_id not in seen]
    method = cfg['method']
    a = [] if method == 'cluster_only' else [x for x in _als_list(s, reviewer_id, cfg['candidates'])
                                             if x not in seen]
    if method == 'cluster_only' or (method == 'als_only' and not a):
        ids, how = c, 'your cluster\'s list'
    elif method == 'als_only':
        ids, how = a, 'ALS'
    elif method == 'fallback':
        if stats.n_pos < cfg['t'] or not a:     # same rule as hybrid_recommender.variants()
            ids, how = c, f'your cluster\'s list (fewer than {cfg["t"]} liked titles)'
        else:
            ids, how = a, 'ALS'
    else:
        ids = _blend(a, c, cfg['alpha'], cfg['rrf_k'], cfg['blend_depth'])
        how = f'ALS blended with your cluster\'s list (weight {cfg["alpha"]} on ALS)'
    return ids[:limit], how, cluster


@st.cache_data(ttl=600, max_entries=128)
def recommend(reviewer_id, genre='', limit=20):
    """(source text, [{'id', 'title', 'url'}]) for a reviewer id; new profiles get the popular list."""
    result = _hybrid(reviewer_id, limit)
    if result is not None:
        ids, how, cluster = result
        source = f'Hybrid K-Means + ALS recommendations: {how} (cluster {cluster})'
    else:
        ids = [r.movie_id for r in get_serving()['popular'].orderBy('rank').select('movie_id').collect()]
        source = 'Popular right now (new profile)'
        if genre:
            keep = {r.movie_id for r in get_metadata()
                    .filter(F.col('movie_id').isin(ids)
                            & F.exists('categories', lambda c: F.lower(c).contains(genre.lower())))
                    .select('movie_id').collect()}
            if keep:
                ids = [x for x in ids if x in keep]
                source += f' in {genre}'
        ids = ids[:limit]
    meta = {r.movie_id: r for r in get_metadata().filter(F.col('movie_id').isin(ids))
            .select('movie_id', 'title', 'url').collect()}
    return source, [{'id': x, 'title': (meta[x].title if x in meta else None) or x,
                     'url': meta[x].url if x in meta else None} for x in ids]


def predict_sentiment(text):
    if not text.strip():
        raise ValueError('Enter a review first.')
    model = get_sentiment()
    row = model.transform(get_spark().createDataFrame([(text,)], ['full_review_text'])).select('prediction', 'probability').first()
    return ('Positive' if row.prediction == 1.0 else 'Negative', float(row.probability[0]), float(row.probability[1]))
