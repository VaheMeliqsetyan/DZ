# -*- coding: utf-8 -*-

import numpy as np
from numpy.fft import fft, fftshift
import tools
import matplotlib.pyplot as plt

class HarmonicPlaneWave:
    ''' Класс с уравнением плоской волны для гармонического сигнала в дискретном виде
    Nl - количество ячеек на длину волны.
    phi0 - начальная фаза.
    Sc - число Куранта.
    eps - относительная диэлектрическая проницаемость среды, в которой расположен источник.
    mu - относительная магнитная проницаемость среды, в которой расположен источник.
    '''

    def __init__(self, Nl, phi0, Sc=1.0, eps=1.0, mu=1.0):
        self.Nl = Nl
        self.phi0 = phi0
        self.Sc = Sc
        self.eps = eps
        self.mu = mu

    def getE(self, m, q):
        '''
        Расчет поля E в дискретной точке пространства m
        в дискретный момент времени q
        '''
        return np.sin(2 * np.pi / self.Nl * (self.Sc * q - np.sqrt(self.mu * self.eps) * m) + self.phi0)
if __name__ == '__main__':

    d = 1e-3
    # Характеристическое сопротивление свободного пространства
    Z0 = 120.0 * np.pi

    # Число Куранта
    Sc = 1.0

    # Магнитная постоянная
    mu0 = np.pi * 4e-7

    # Электрическая постоянная
    eps0 = 8.854187817e-12

    # Скорость света в вакууме
    c = 1.0 / np.sqrt(mu0 * eps0)
    # Расчет "дискретных" параметров моделирования
    

    dt = d / c * Sc
    print (dt)
    # Время расчета в отсчетах
    maxTime_sec = 100e-9
    maxTime = int(np.ceil(maxTime_sec / dt))
    
    # Размер области моделирования в отсчетах
    sizeX_m = 5
    maxSize = int(np.ceil(sizeX_m / d))
    layer_x = 0
    layer_x_DX=int(np.ceil(layer_x / d))
    layer_x_end=5
    layer_x_end_DX=int(np.ceil(layer_x_end / d))

    # Положение источника в отсчетах
    sourcePos = 0.15
    sourcePos = int(np.ceil(sourcePos / d))

    # Датчики для регистрации поля
    probesPos = 1.70
    probesPos = [int(np.ceil(probesPos / d))]
    probes = [tools.Probe(pos, maxTime) for pos in probesPos]

    # Параметры среды
    eps = np.ones(maxSize)
    eps[layer_x_DX:] = 2.5
    eps[layer_x_end_DX:] = 8
    mu = np.ones(maxSize-1)
    
    Ez = np.zeros(maxSize)
    Ezspectrum = np.zeros(maxTime)
    Hy = np.zeros(maxSize - 1)
    Nl = 60
    phi0=-2*np.pi/Nl

    source = HarmonicPlaneWave(Nl,phi0)

    # Коэффициенты для расчета ABC второй степени
    # Sc' для левой границы
    Sc1Left = Sc / np.sqrt(mu[0] * eps[0])

    k1Left = -1 / (1 / Sc1Left + 2 + Sc1Left)
    k2Left = 1 / Sc1Left - 2 + Sc1Left
    k3Left = 2 * (Sc1Left - 1 / Sc1Left)
    k4Left = 4 * (1 / Sc1Left + Sc1Left)

    # Sc' для правой границы
    Sc1Right = Sc / np.sqrt(mu[-1] * eps[-1])

    k1Right = -1 / (1 / Sc1Right + 2 + Sc1Right)
    k2Right = 1 / Sc1Right - 2 + Sc1Right
    k3Right = 2 * (Sc1Right - 1 / Sc1Right)
    k4Right = 4 * (1 / Sc1Right + Sc1Right)

    # Ez[0: 2] в предыдущий момент времени (q)
    oldEzLeft1 = np.zeros(3)

    # Ez[0: 2] в пред-предыдущий момент времени (q - 1)
    oldEzLeft2 = np.zeros(3)

    # Ez[-3: -1] в предыдущий момент времени (q)
    oldEzRight1 = np.zeros(3)

    # Ez[-3: -1] в пред-предыдущий момент времени (q - 1)
    oldEzRight2 = np.zeros(3)


    # Параметры отображения поля E
    display_field = Ez
    display_ylabel = 'Ez, В/м'
    display_ymin = -1.1
    display_ymax = 1.1

    # Создание экземпляра класса для отображения
    # распределения поля в пространстве
    display = tools.AnimateFieldDisplay(maxSize,
                                        display_ymin, display_ymax,
                                        display_ylabel,d,dt)

    display.activate()
    display.drawProbes(probesPos)
    display.drawSources([sourcePos])
    display.drawBoundary(layer_x_DX)
    display.drawBoundary(layer_x_end_DX)
    

    for q in range(1, maxTime):
        # Расчет компоненты поля H
        Hy[:] = Hy + (Ez[1:] - Ez[:-1]) * Sc / (Z0 * mu)

        # Источник возбуждения с использованием метода
        # Total Field / Scattered Field
        Hy[sourcePos - 1] -= Sc / (Z0 * mu[sourcePos - 1]) * source.getE(0, q)

        # Расчет компоненты поля E
        Ez[1:-1] = Ez[1: -1] + (Hy[1:] - Hy[: -1]) * Sc * Z0 / eps[1: -1]

        # Источник возбуждения с использованием метода
        # Total Field / Scattered Field
        Ez[sourcePos] += (Sc / (np.sqrt(eps[sourcePos] * mu[sourcePos])) *
                          source.getE(-0.5, q + 0.5))

        # Граничные условия ABC второй степени (слева)
        Ez[0] = (k1Left * (k2Left * (Ez[2] + oldEzLeft2[0]) +
                           k3Left * (oldEzLeft1[0] + oldEzLeft1[2] - Ez[1] - oldEzLeft2[1]) -
                           k4Left * oldEzLeft1[1]) - oldEzLeft2[2])

        oldEzLeft2[:] = oldEzLeft1[:]
        oldEzLeft1[:] = Ez[0: 3]
        # Регистрация поля в датчиках
        for probe in probes:
            probe.addData(Ez, Hy)
            


        if q % 200 == 0:
            display.updateData(display_field, q)


    display.stop()

    for q in range(1, maxTime):
        Ezspectrum[q]=probes[0].E[q]
    

    # Отображение сигналов, сохраненных в датчиках
    tools.showProbeSignals(probes, -1.1, 1.1,dt)

    # Расчет спектра
    size = maxTime

    df = 1 / (size * dt)
    print(Ezspectrum)
    
    spectrum = np.abs(fft(Ezspectrum))
    spectrum = fftshift(spectrum)

    # Расчет частоты
    freq = np.arange(-size / 2 * df, size / 2 * df, df+1)
    # Отображение спектра
    plt.subplot(1, 2, 2)
    plt.plot(freq, spectrum / np.max(spectrum))
    plt.grid()
    plt.xlabel('Частота, Гц')
    plt.ylabel('|S| / |Smax|')
    plt.xlim(0e9, 6e9)

    plt.subplots_adjust(wspace=0.4)
    plt.show()
