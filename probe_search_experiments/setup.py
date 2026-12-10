from glob import glob

from setuptools import find_packages, setup

package_name = 'probe_search_experiments'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='smuchars',
    maintainer_email='mucharski.selim@gmail.com',
    description='Narzędzia symulacyjne dla probe_search (lokalizacja, sędzia, epizody).',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ground_truth_localization = '
            'probe_search_experiments.ground_truth_localization:main',
            'physics_step_test = probe_search_experiments.physics_step_test:main',
            'probe_watch = probe_search_experiments.probe_watch:main',
            'sample_store = probe_search_experiments.sample_store:main',
            'run_series = probe_search_experiments.run_series:main',
            'grasp_test = probe_search_experiments.grasp_test:main',
            'calib_collect = probe_search_experiments.calib_collect:main',
            'drive_test = probe_search_experiments.drive_test:main',
            'drive_series = probe_search_experiments.drive_series:main',
        ],
    },
)
