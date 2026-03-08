from setuptools import find_packages, setup

package_name = 'sync_logger'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='Sync logger: export /sim/rgb, /sim/depth, /sim/imu to PNG + Parquet',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'sync_logger = sync_logger.sync_logger_node:main',
        ],
    },
)
