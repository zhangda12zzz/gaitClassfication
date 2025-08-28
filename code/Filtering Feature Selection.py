#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# @Time    : 2023-07-19 9:22
# @Author  : zx
# @FileName: Correlation_analysis_data
# @Software: PyCharm
import os
os.environ["OMP_NUM_THREADS"] = "1"


import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pyecharts.charts import HeatMap
import pyecharts.options as opts
from copy import copy


class cal_corr:

    def __init__(self, df, n_clusters=5, threshold=0.7):
        # 对所有变量矩阵先进行处理
        self.df = self.handle_df(df.copy())
        # Kmeans聚类的时候指定聚成几类
        self.n_clusters = n_clusters
        # 相关性筛选时的阈值
        self.threshold = threshold
        # 变量的相关矩阵存下来
        self.corr = None

    @property
    def corr_matrix(self):
        # 变量的相关矩阵
        return self.corr

    @property
    def corr_pairs(self):
        # 变量两两间的相关系数对
        return self.pairs

    def handle_df(self, df):
        '''
        先处理一下变量矩阵：
        类别型变量做编码处理
        缺失值填充为中位数
        所有变量做一下均一化处理
        '''

        for item in df.select_dtypes(include=["object"]):
            df[item] = df[item].astype('category').cat.codes

        df = df.fillna(df.median())
        df = pd.DataFrame(StandardScaler().fit_transform(df), columns=df.columns)
        print(df.shape)
        return df

    def order_by_kmeans(self):
        '''
        根据Kmeans聚类结果对变量进行排序
        '''

        kk = KMeans(n_clusters=self.n_clusters, n_init=10)
        res = kk.fit_predict(self.df.T)

        self.df = self.df._append(pd.Series(res, index=self.df.columns), ignore_index=True)
        self.df.sort_values(by=self.df.shape[0] - 1, axis=1, inplace=True)
        self.df.drop(self.df.shape[0] - 1, inplace=True)

        print(self.df.shape)

    def corr_heat_map(self):
        '''
        计算相关矩阵，并使用pyecharts的heat_map呈现
        '''

        self.order_by_kmeans()

        self.corr = self.df.corr(method="pearson")
        self.corr = self.corr.round(3)
        self.corr = self.corr.apply(lambda x: abs(x))
        myvalues = []
        for i in range(len(self.corr.index)):
            for j in range(len(self.corr.index)):
                tmp = [i, j, self.corr.iloc[i, j]]
                myvalues.append(copy(tmp))
        self.__setattr__('pairs', myvalues)

        heat_map = HeatMap(init_opts=opts.InitOpts(width="3000px", height="3000px")) \
            .add_xaxis(list(self.corr.columns)) \
            .add_yaxis("corr", list(self.corr.index), myvalues) \
            .set_global_opts(
            title_opts=opts.TitleOpts(title="模型变量相关性"),
            datazoom_opts=[opts.DataZoomOpts(is_show=True, is_realtime=True), ],
            visualmap_opts=opts.VisualMapOpts(min_=-1.2, max_=1.2, pos_right=20),
            toolbox_opts=opts.ToolboxOpts(is_show=True),
            xaxis_opts=opts.AxisOpts(type_="category", is_scale=True, is_inverse=True,
                                     axislabel_opts=opts.LabelOpts(is_show=True, rotate=-60)),
            yaxis_opts=opts.AxisOpts(is_scale=True, is_inverse=False,
                                     axislabel_opts=opts.LabelOpts(is_show=True, position="right")),
            tooltip_opts=opts.TooltipOpts(is_show=False)) \
            .set_series_opts(label_opts=opts.LabelOpts(is_show=False, position="insideBottom"))

        heat_map.render()

    def drop_hight_corr(self):
        '''
        根据上述算法，删除相关性高的变量
        '''

        cor_pair = self.pairs
        cor_pair.sort(key=lambda x: x[2], reverse=True)
        del_pair = []
        del_col = []
        for item in cor_pair:
            if (item[0] == item[1]) | (set(item[:2]) in del_pair) | (item[0] in del_col) | (item[1] in del_col):
                continue

            if item[2] > self.threshold:
                c1 = self.corr.iloc[item[0], [x for x in range(self.corr.shape[0]) if x not in del_col]].mean()
                c2 = self.corr.iloc[item[1], [x for x in range(self.corr.shape[0]) if x not in del_col]].mean()

                del_col.append(item[0] if c1 > c2 else item[1])
                del_pair.append(set(item[:2]))
            else:
                break

        del_col_name = self.corr.iloc[:, del_col].columns
        
        self.df.drop(del_col_name, axis=1, inplace=True)
        return list(del_col_name)


if __name__ == '__main__':
    df = pd.read_csv('../data/train.csv', header=0)

    # 在当前路径下产生的render.html文件即为相关矩阵热力图
    c = cal_corr(df, n_clusters=5, threshold=0.6)
    c.corr_heat_map()

    # 删除df中相关性高的变量
    del_col = c.drop_hight_corr()
    data_df = df.drop(del_col, axis=1)

    data_df.to_csv('../data/train_filtering.csv', index=False)
    print(data_df.shape)
    print(len(del_col))

    filtered_columns = data_df.columns

    test_df = pd.read_csv('../data/test.csv')

    filtered_test_df = test_df[filtered_columns]

    filtered_test_df.to_csv('../datatest_filtering.csv', index=False)
    print(filtered_test_df.shape)
