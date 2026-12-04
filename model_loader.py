
""" loads the save model from HDFS"""
import os
import streamlit as st
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.recommendation import ALSModel

ROOT = os.environ.get('CINESPARK_ROOT', 'hdfs:///TermProject').rstrip('/')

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
def get_als():
    spark = get_spark()
    return (ALSModel.load(ROOT + '/models/als_model'),
            spark.read.parquet(ROOT + '/models/user_mapping'),
            spark.read.parquet(ROOT + '/models/item_mapping'))

@st.cache_resource
def get_metadata():
    df = get_spark().read.json(ROOT + '/data_files/meta_Movies_and_TV.jsonl')
    image = F.try_element_at(F.col('images'),F.lit(1))
    fields = df.schema['images'].dataType.elementType.fieldNames()
    urls = [image.getField(k) for k in ('large','hi_res','1080w','1920w','360w') if k in fields]
    poster = F.coalesce(*urls) if urls else F.lit(None).cast('string')
    return df.select(F.col('parent_asin').alias('movie_id'), 'title', 'categories',
                     poster.alias('url'), 'average_rating', 'rating_number').dropDuplicates(['movie_id'])

@st.cache_data(ttl=600, max_entries=128)
def recommend(reviewer_id, genre='', limit=20):
    model, users, items = get_als()
    meta = get_metadata()
    user = users.filter(F.col('reviewer_id') == reviewer_id).select('user_idx')
    if user.take(1):
        ranked = (model.recommendForUserSubset(user, limit)
                  .select(F.explode('recommendations').alias('rec'))
                  .select(F.col('rec.item_idx').alias('item_idx'), F.col('rec.rating').alias('score'))
                  .join(items, 'item_idx').join(meta, 'movie_id', 'left')
                  .orderBy(F.desc('score')))
        source = 'ALS personalized recommendations'
    else:
        ranked = meta.filter(F.col('movie_id').isNotNull() & F.col('title').isNotNull())
        if genre:
            matched = ranked.filter(F.exists('categories', lambda c: F.lower(c).contains(genre.lower())))
            if matched.take(1):
                ranked = matched
        ranked = ranked.withColumn('score', F.log1p('rating_number') * F.col('average_rating')).orderBy(F.desc_nulls_last('score'), 'movie_id')
        source = 'Popularity fallback (new reviewer)'
    rows = ranked.select('movie_id','title','url').limit(limit).collect()
    return source, [{'id': r.movie_id, 'title': r.title or r.movie_id, 'url': r.url} for r in rows]

def predict_sentiment(text):
    if not text.strip():
        raise ValueError('Enter a review first.')
    model = get_sentiment()
    row = model.transform(get_spark().createDataFrame([(text,)], ['full_review_text'])).select('prediction','probability').first()
    return ('Positive' if row.prediction == 1.0 else 'Negative', float(row.probability[0]), float(row.probability[1]))
