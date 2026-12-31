#pragma once
#include <condition_variable>
#include <future>
#include <thread>
#include <mutex>

// Reuse the file reader and its OpenMP team across JPEG batches. Only the
// current transmission and the next batch share storage. The worker is
// destroyed before the buffers and events touched by any outstanding read.
class ReaderThread {
    std::mutex mutex;
    std::condition_variable ready;
    std::packaged_task<double()> pending;
    bool stop=false;
    std::thread worker;
    void process(){
        while(true){
            std::packaged_task<double()> task;
            {
                std::unique_lock<std::mutex> guard(mutex);
                ready.wait(guard,[this]{return stop||pending.valid();});
                if(!pending.valid())return;
                task=std::move(pending);
            }
            task();
        }
    }
public:
    explicit ReaderThread(bool enabled){
        if(enabled)worker=std::thread([this]{process();});
    }
    template<class Run>
    std::future<double> submit(Run run){
        if(!worker.joinable())return std::async(std::launch::async,std::move(run));
        std::packaged_task<double()> task(std::move(run));
        auto result=task.get_future();
        {
            std::lock_guard<std::mutex> guard(mutex);
            if(pending.valid())throw std::logic_error("JPEG reader queue occupied");
            pending=std::move(task);
        }
        ready.notify_one();
        return result;
    }
    ~ReaderThread(){
        if(worker.joinable()){
            {
                std::lock_guard<std::mutex> guard(mutex);
                stop=true;
            }
            ready.notify_one();
            worker.join();
        }
    }
};
